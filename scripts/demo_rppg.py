"""Task 4.2 mock-mode demo: rPPG heart rate, end to end, one good + one bad clip.

Run from the repo root:

    python scripts/demo_rppg.py

It drives the live backend through the same `/api/image_studio/rppg/*` call
`frontend/js/image_studio.js` makes from the rPPG pane, for the two clips the
task's "Done when" names -- one STEADY clip (should yield a plausible BPM +
waveform) and one deliberately MOVING clip (should trigger the unreliable-result
path) -- and prints what each result pane would render:

1. opening the product loads nothing -- the VRAM meter (Model Manager estimate)
   stays at 0, and stays there THROUGHOUT (rPPG is CPU-only -- the Task-4.2 "No
   GPU load ... zero VRAM use");
2. each submit runs the pipeline: decode the clip -> forehead/cheek ROI trace
   (MediaPipe in real mode; a geometric box in mock) -> POS (rPPG-Toolbox, CPU) +
   the signal-quality gate -> BPM (or an honest "unreliable" result) + a
   matplotlib waveform PNG;
3. the steady clip yields a plausible BPM + a real waveform PNG; the moving clip
   yields the "unreliable -- retry with steady lighting and stillness" result
   instead of a bogus number;
4. both mandatory notices ("wellness/novelty, NOT medical" + the
   lighting/motion/skin-tone sensitivity caveat) ride on every job;
5. leaving the product unloads the extractor -> the meter is still 0; wiping the
   session drops the job.

Runs against the real FastAPI app via `TestClient` (no server, no network). In
the sandbox (`EXECUTION_MODE="mock"`) the ROI is a geometric box rather than
MediaPipe landmarks, but the clip decode, the POS estimate, the quality gate, the
matplotlib waveform, the Model-Manager lazy-load, and the ZERO-VRAM bookkeeping
are ALL real. Real MediaPipe landmark ROIs + real webcam capture in a browser
land in Phase 8 (docs/DEFERRED_VERIFICATION.md, DV-171+).

The clips are synthetic (a textured head-on "face" with an embedded green pulse;
the bad one is jittered frame-to-frame to simulate head/camera motion). The
waveform PNGs are saved to `scratch_rppg/` so you can open them.

Tip: `OFFLINE_AI_RPPG_MOCK_STAGE_DELAY_S=0.4 python scripts/demo_rppg.py`
paces the progress bar so you can watch the phases advance.
"""

from __future__ import annotations

import base64
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def synth_face(w: int, h: int, seed: int = 7) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    img[:, :, 0] = 150 + 20 * np.sin(xx / 9.0)
    img[:, :, 1] = 120 + 16 * np.cos(yy / 8.0)
    img[:, :, 2] = 110 + 12 * np.sin((xx + yy) / 15.0)
    img += rng.normal(0, 48, (h, w, 1))
    cv2.circle(img, (int(w * 0.40), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    cv2.circle(img, (int(w * 0.60), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    return np.clip(img, 0, 255)


def write_clip(path: Path, *, fps: int = 30, seconds: float = 20, bpm: float = 72,
               amp: float = 6.0, motion_px: int = 0, w: int = 192, h: int = 144) -> Path:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("opencv could not open an mp4 writer (need ffmpeg support)")
    base = synth_face(w, h)
    rng = np.random.default_rng(1)
    for i in range(int(fps * seconds)):
        frame = base.copy()
        frame[:, :, 1] += amp * math.sin(2 * math.pi * bpm / 60.0 * i / fps)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if motion_px:
            sx = int(rng.integers(-motion_px, motion_px + 1))
            sy = int(rng.integers(-motion_px, motion_px + 1))
            frame = np.roll(frame, (sy, sx), axis=(0, 1))
        writer.write(frame)
    writer.release()
    return path


def clip_data_url(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


def models_status(client, label: str) -> None:
    status = client.get("/api/models/status").json()
    print(f"  {label}: loaded={status['loaded_models']}  "
          f"est_vram_gb={status['estimated_vram_gb']}")


def poll(client, job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60), f"job {job_id} did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None
    model_manager.get_manager().release_all()

    from fastapi.testclient import TestClient

    client = TestClient(app=__import__("backend.main", fromlist=["app"]).app)

    out_dir = Path(__file__).resolve().parent.parent / "scratch_rppg"
    out_dir.mkdir(exist_ok=True)
    clip_dir = out_dir / "clips"
    clip_dir.mkdir(exist_ok=True)

    rule("1. Opening rPPG loads nothing; rPPG is CPU-only -> VRAM stays 0")
    client.post("/api/products/image_studio/activate")
    models_status(client, "after activate")

    clips = [
        ("steady", "a steady, well-lit clip (~72 BPM embedded)", dict(bpm=72, motion_px=0)),
        ("moving", "a deliberately MOVING clip (should be flagged unreliable)", dict(bpm=72, motion_px=20)),
    ]
    rule("2. Estimate on one good clip + one deliberately-bad (moving) clip")
    peak_vram_ok = True
    steady_reliable = moving_unreliable = False
    both_notices_ok = True
    for name, label, kw in clips:
        clip_path = write_clip(clip_dir / f"{name}.mp4", seconds=20, **kw)
        job = client.post(
            "/api/image_studio/rppg/estimate",
            json={"clip": clip_data_url(clip_path)},
        ).json()
        final = poll(client, job["id"])
        meta = final["meta"]
        result = meta.get("result", {})
        during_vram = meta.get("est_vram_gb")
        during_loaded = meta.get("loaded_models")
        q = (result.get("quality") or {}).get("summary", {})

        # Save the waveform PNG.
        png = data_url_bytes(final["images"][0]["data_url"])
        (out_dir / f"{name}_waveform.png").write_bytes(png)

        this_vram_ok = during_loaded == [config.RPPG_KEY] and during_vram == 0.0
        peak_vram_ok = peak_vram_ok and this_vram_ok
        notices = meta.get("notices", {})
        has_notices = ("NOT a medical device" in notices.get("not_medical", "")
                       and "skin tone" in notices.get("sensitivity", "").lower())
        both_notices_ok = both_notices_ok and has_notices

        print(f"\n  [{label}]")
        print(f"    {final['phase']}")
        if meta.get("reliable"):
            print(f"    BPM: {meta['bpm']}  (SNR {result.get('snr_db')} dB)")
            steady_reliable = steady_reliable or (name == "steady")
        else:
            print(f"    UNRELIABLE -> {meta.get('reason')}")
            moving_unreliable = moving_unreliable or (name == "moving")
        print(f"    quality: motion={q.get('mean_motion')}, "
              f"brightness={q.get('mean_brightness')}, coverage={q.get('coverage')}, "
              f"{q.get('duration_s')}s @ {q.get('fps')}fps")
        print(f"    during estimate: loaded={during_loaded}, est_vram_gb={during_vram} "
              f"-> {'OK (0GB, CPU only)' if this_vram_ok else 'UNEXPECTED'}")
        print(f"    notices on job: not-medical + sensitivity present = {has_notices}")
        print(f"    saved: scratch_rppg/{name}_waveform.png (+ clips/{name}.mp4)")

    rule("3. Leaving Image Studio unloads the extractor -> meter still 0")
    models_status(client, "before leave")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    models_status(client, "after leave")
    gone = client.get(f"/api/image_studio/job/{job['id']}").status_code == 404
    print(f"  job dropped by the exit-wipe: {gone}")

    rule("SUMMARY")
    baseline_ok = client.get("/api/models/status").json()["estimated_vram_gb"] == 0.0
    all_ok = (steady_reliable and moving_unreliable and peak_vram_ok
              and both_notices_ok and gone and baseline_ok)
    print(f"  steady clip -> plausible BPM + waveform: {'OK' if steady_reliable else 'CHECK'}")
    print(f"  moving clip -> unreliable-result path:   {'OK' if moving_unreliable else 'CHECK'}")
    print(f"  both notices visible on every job:       {'OK' if both_notices_ok else 'CHECK'}")
    print(f"  ZERO VRAM throughout (CPU only):         "
          f"{'OK' if peak_vram_ok and baseline_ok else 'CHECK'}")
    print(f"\n  {'ALL GOOD' if all_ok else 'SOMETHING NEEDS A LOOK'} -- "
          f"waveforms + clips saved under scratch_rppg/")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
