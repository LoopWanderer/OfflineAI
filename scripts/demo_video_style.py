"""Video Studio Style demo: every look over one clip, on the CPU (no model, no server).

Run from the repo root:

    python scripts/demo_video_style.py [--clip CLIP.mp4] [--strength 0.5] [--out DIR]

It drives the same `/api/video_studio/style` calls the page makes, through
`TestClient`. Style has no mock: this is the real result. Without `--clip` it draws
a small moving one. For each look it saves the clip and prints how long it took and
how steady it is: the mean change from frame to frame where the source stands still,
next to the source's own (the source's is its noise, so a look at or below it does
not shimmer). `sheet.png` shows three moments of every look under the source's.
"""

from __future__ import annotations

import argparse
import base64
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import clip_io, session  # noqa: E402
from backend.products.video_studio import jobs  # noqa: E402

BASE = "/api/video_studio"


def _draw_clip(path: Path) -> Path:
    """Two seconds of a ball crossing a shaded wall."""
    ramp = np.linspace(120, 220, 384, dtype=np.float32)
    wall = np.repeat(np.stack([ramp * 0.75, ramp * 0.9, ramp], -1)[None], 256, 0).astype(np.uint8)
    cv2.rectangle(wall, (290, 60), (350, 220), (60, 90, 40), -1)
    with clip_io.Mp4Writer(path, (384, 256), 24) as out:
        for i in range(48):
            frame = wall.copy()
            cv2.circle(frame, (60 + 4 * i, 130), 34, (60, 80, 210), -1, cv2.LINE_AA)
            out.write(frame)
    return path


def _read(path: Path) -> list:
    info = clip_io.probe_video(path)
    if info is None:
        raise SystemExit(f"{path} could not be read")
    size = (clip_io.even(info.width), clip_io.even(info.height))
    with clip_io.ClipReader(path, size, max_frames=info.frames) as reader:
        return list(reader)


def still_change(frames: list, source: list) -> float:
    """The mean change (in levels of 255) from one frame to the next, counted only
    where the source barely changes."""
    values = []
    for k in range(1, min(len(frames), len(source))):
        moved = cv2.absdiff(source[k], source[k - 1]).max(axis=2).astype(np.float32)
        still = cv2.GaussianBlur(moved, (0, 0), 3) < 2.0
        if still.any():
            values.append(float(cv2.absdiff(frames[k], frames[k - 1])[still].mean()))
    return float(np.mean(values)) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", type=Path, help="the clip to style (default: a drawn one)")
    parser.add_argument("--strength", type=float, default=0.5, help="0 subtle .. 1 strong")
    parser.add_argument("--out", type=Path, help="where the clips go (default: a temp folder)")
    args = parser.parse_args()
    if clip_io.ffmpeg_path() is None:
        print("This demo needs ffmpeg.")
        return 1
    out_dir = args.out or Path(tempfile.mkdtemp(prefix="video_style_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    clip = args.clip or _draw_clip(out_dir / "source.mp4")
    source = _read(clip)
    url = "data:video/mp4;base64," + base64.b64encode(clip.read_bytes()).decode()

    from backend.main import app

    failed = 0
    with TestClient(app) as client:
        caps = client.get(f"{BASE}/style/presets").json()["caps"]
        print(f"\n{caps['expectation']}\n")
        rows = []
        for look in caps["presets"]:
            started = time.time()
            job = client.post(f"{BASE}/style", json={
                "clip": url, "preset": look["id"], "strength": args.strength}).json()
            jobs.join(job["id"])
            took = time.time() - started
            job = client.get(f"{BASE}/job/{job['id']}").json()
            if job["status"] != "complete":
                print(f"  {look['label']:20s} FAILED: {job['error']}")
                failed += 1
                continue
            path = out_dir / job["clips"][0]["download_name"]
            path.write_bytes(client.get(job["clips"][0]["download_url"]).content)
            frames = _read(path)
            shape = job["meta"]["clip"]
            print(f"  {look['label']:20s} {took:6.1f} s  {shape['width']}x{shape['height']}, "
                  f"{len(frames)} frames, still areas change {still_change(frames, source):.2f} "
                  f"a frame (source {still_change(source, source):.2f}) -> {path.name}")
            rows.append(frames)
        session.get_store().wipe_all()
    size = rows[0][0].shape[1::-1] if rows else None
    if size:
        moments = [int(len(source) * t) for t in (0.1, 0.5, 0.9)]
        sheet = [np.hstack([cv2.resize(row[min(k, len(row) - 1)], size) for k in moments])
                 for row in [source, *rows]]
        cv2.imwrite(str(out_dir / "sheet.png"), np.vstack(sheet))
    print(f"\nClips and sheet.png: {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
