"""Task 7.4 mock-mode demo: Video Studio style transfer (preset restyle over V2V).

Run from the repo root:

    python scripts/demo_video_style.py

Reproduces the Task-7.4 manual test in the sandbox (`EXECUTION_MODE="mock"`):
"one clip x two presets" -- a short input clip is restyled in TWO different
presets while its motion + composition survive. It drives the exact
`/api/video_studio/*` calls `frontend/js/video_style.js` makes, against the real
FastAPI app via `TestClient` (no server process, no network):

  1. GET  /style/presets     print the preset catalogue + the HARD caps + the
                             honest expectation line.
  2. For TWO presets at two strengths (subtle / strong) on the SAME clip:
       POST /style           start the pollable job -- Style runs the Wan V2V
                             recipe, acquiring the GPU EXCLUSIVELY (everything
                             else unloads first), preset prompt + tuned denoise
                             baked in.
       poll /job/{id}        watch step progress + the ETA count down.
       GET  /result/{id}/{n} download the restyled clip (mp4 on hardware; a
                             genuinely-viewable animated WebP in the sandbox).
  3. Prove EXCLUSIVITY: while Wan is resident, another product's load is refused
     with ExclusiveGpuLockError; Release VRAM clears it.

Style is a THIN layer over Task 7.1's V2V: no new pipeline, no new model. The
(preset, strength) pair maps to a composed prompt + a BOUNDED denoise (clamped to
the motion-preserving V2V window), then the SAME exclusive-Wan render path runs.

Only the REAL Wan V2V restyle + real VRAM + look quality are Phase-8 ledger rows
(docs/DEFERRED_VERIFICATION.md, DV-270..DV-273). Here every line of plumbing runs
for real; the clip itself is the Pillow mock (the input's own frames re-timed with
a denoise-scaled restyle tint, so MOTION is preserved).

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


def _clip_data_url(frames: int = 10) -> str:
    """A tiny moving animated WebP so the restyle mock has real MOTION to keep."""
    imgs = []
    for i in range(frames):
        im = Image.new("RGB", (384, 256), (24, 28, 48))
        for x in range(384):
            im.putpixel((x, (i * 22 + x) % 256), (250, 130, 60))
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


def _save_clip(client: TestClient, clip: dict, out_dir: Path, tag: str) -> Path:
    dl = client.get(clip["download_url"])
    ext = Path(clip["download_name"]).suffix or ".webp"
    path = out_dir / f"style_{tag}{ext}"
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

    out_dir = Path(tempfile.mkdtemp(prefix="video_style_demo_"))

    with TestClient(m.app) as client:
        print("\n=== Video Studio — style transfer (preset restyle over V2V, mock mode) ===\n")

        body = client.get(f"{BASE}/style/presets").json()
        caps = body["caps"]
        print("HARD CAPS:")
        print(f"  duration ≤ {caps['max_seconds']}s   fps {caps['fps']}   "
              f"long edge ≤ {caps['max_edge']}px   (Wan2.2 TI2V-5B V2V, EXCLUSIVE, "
              f"est peak ≈ {caps['est_peak_vram_gb']}GB, margin {caps['vram_margin_gb']}GB < 16GB)")
        print(f"  expectation: \"{caps['expectation']}\"")
        print(f"  capability : {body['capability']['reason']}\n")

        print(f"STYLE PRESETS ({len(caps['presets'])}):")
        for p in caps["presets"]:
            print(f"  {p['id']:12s} {p['label']:20s} denoise {p['denoise_lo']:.2f}–{p['denoise_hi']:.2f}  "
                  f"— {p['description']}")
        print()

        clip = _clip_data_url()

        # The Task-7.4 manual test: ONE clip x TWO presets (at contrasting strengths).
        scenarios = [
            ("anime-strong", {"preset": "anime", "strength": 0.85}),
            ("watercolor-subtle", {"preset": "watercolor", "strength": 0.25}),
        ]

        peak_rows = []
        for tag, opts in scenarios:
            payload = {"clip": clip, "steps": 12, "seconds": 4, "edge": 704, **opts}
            print(f"--- {tag} — POST /style (preset={opts['preset']}, "
                  f"strength={opts['strength']}) ---")
            r = client.post(f"{BASE}/style", json=payload)
            assert r.status_code == 200, (tag, r.status_code, r.text)
            done = _wait(client, r.json()["id"])
            assert done["status"] == "complete", (tag, done.get("error"))
            out = done["clips"][0]
            meta = done["meta"]
            st = meta["style"]
            path = _save_clip(client, out, out_dir, tag)
            swap = meta["model_swap"]
            print(f"  ✓ {st['label']} @ strength {st['strength']:.2f} -> denoise "
                  f"{st['denoise']:.3f} (window {st['denoise_window'][0]:.2f}–"
                  f"{st['denoise_window'][1]:.2f}, bounded to keep motion)")
            print(f"    clip: {out['mime']}, ~{out['seconds']:.0f}s @ {out['fps']}fps, "
                  f"{out['frames']} frames -> {path.name} ({path.stat().st_size} bytes)")
            print(f"    prompt: \"{st['composed_prompt'][:88]}…\"")
            print(f"    exclusive holder = {meta['exclusive_holder']}, unloaded first "
                  f"= {swap['unloaded_others'] or 'nothing'}, est peak VRAM "
                  f"{meta['est_peak_vram_gb']}GB (margin {meta['vram_margin_gb']}GB < 16GB)\n")
            peak_rows.append((tag, meta["est_peak_vram_gb"], meta["vram_margin_gb"]))

        # -- exclusivity: another product is blocked while Wan is resident --------
        print("--- exclusivity: Wan holds the GPU EXCLUSIVELY (Style is the same base) ---")
        print(f"  exclusive holder now: {manager.exclusive_product()}")
        try:
            manager.acquire("image_studio", ["image_primary"])
            print("  ✗ ERROR: expected ExclusiveGpuLockError")
        except model_manager.ExclusiveGpuLockError as exc:
            print(f"  ✓ image_studio blocked: {exc}")
        manager.release_all()
        print(f"  ✓ after Release VRAM: exclusive holder = {manager.exclusive_product()}, "
              f"loaded = {manager.status()['loaded_models']}\n")

        print("=== PEAK-VRAM TABLE (est; real numbers are Phase-8 DV-270..273) ===")
        for tag, peak, margin in peak_rows:
            print(f"  {tag:20s} est peak {peak:>5.1f}GB   margin {margin:>4.1f}GB under 16GB")
        print(f"\nClips written to: {out_dir}")
        print("(mock = the input clip's own frames re-timed + tinted, motion preserved; "
              "on the production GPU these are real Wan2.2 V2V restyles.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
