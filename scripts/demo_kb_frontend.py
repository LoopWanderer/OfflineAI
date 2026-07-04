"""Task 0.11 mock-mode demo: the Knowledge Base frontend flow, end to end.

Run from the repo root:

    python scripts/demo_kb_frontend.py

It drives the live backend through the SAME /api/kb/* calls
`frontend/js/kb.js` makes from `frontend/pages/knowledge_base.html`, and
prints what the page would render at each step:

1. loads the (empty) list -> the "empty" state the page shows on first open;
2. UPLOADS one of each media type via POST /api/kb/add (multipart, field
   "file") -- documents, an image, a video, and audio (mp3/wav) -- exactly
   as a drag-and-drop / file-picker upload does;
3. POLLS GET /api/kb/status/{doc_id} for each, printing the per-item
   progress the page's progress bar shows -- the VIDEO visibly advances
   through keyframe captioning + audio transcription;
4. lists the items (name / type / size / status) the managed list renders,
   including each item's Open-vs-Download label (docx downloads);
5. OPENS an original via GET /api/kb/file/{doc_id} (the "Open" button);
6. DELETES one item, then CLEARS the rest (the "Clear Knowledge Base"
   button) -- and shows the list empty afterwards;
7. simulates a SERVER RESTART and shows the list is still empty (the KB is
   wiped on start/stop).

This runs against the real FastAPI app via TestClient (no separate server
process, no network), with the KB pointed at a temp store. In the sandbox
(EXECUTION_MODE="mock") captions/transcripts are deterministic placeholders,
but every route, the async background ingestion, the pollable progress, the
file server, delete/clear, and the restart wipe run for real.
"""

from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

# Give the MOCK ingest stages a small pause so a sandbox run visibly advances
# through captioning/transcription (no effect in real mode). Set before
# importing backend.config (which reads env at import time).
os.environ.setdefault("OFFLINE_AI_KB_MOCK_INGEST_STAGE_DELAY_S", "0.15")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402
from backend.knowledge_base import ingest, kb_service, retrieve  # noqa: E402


# ---------------------------------------------------------------------------
# Media samples
# ---------------------------------------------------------------------------


def make_txt() -> bytes:
    return (
        "Paris is the capital of France. The Eiffel Tower stands on the "
        "Champ de Mars.\n\nBerlin is the capital of Germany."
    ).encode("utf-8")


def make_png() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(image).ellipse((12, 12, 52, 52), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(seconds: float = 4.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(struct.pack("<%dh" % frames, *([0] * frames)))
    return buf.getvalue()


def make_fake_mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128


def make_docx() -> bytes:
    import docx

    buf = io.BytesIO()
    d = docx.Document()
    d.add_paragraph("This is a Word document added to the Knowledge Base.")
    d.save(buf)
    return buf.getvalue()


SAMPLES = [
    ("france.txt", "text/plain", make_txt),
    ("red_circle.png", "image/png", make_png),
    ("clip.mp4", "video/mp4", make_fake_mp4),
    ("narration.wav", "audio/wav", make_wav),
    (
        "report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        make_docx,
    ),
]


def rule(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    units = ["KB", "MB", "GB"]
    v = n / 1024.0
    i = 0
    while v >= 1024 and i < len(units) - 1:
        v /= 1024.0
        i += 1
    return f"{v:.1f} {units[i]}"


def poll_to_done(c, doc_id: str, timeout: float = 15.0) -> dict:
    """Poll GET /api/kb/status/{id} like kb.js, printing each new stage."""
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        s = c.get(f"/api/kb/status/{doc_id}").json()
        key = (s["stage"], round(s["progress"], 2))
        if key != last:
            bar_len = 24
            filled = int(s["progress"] * bar_len)
            bar = "#" * filled + "-" * (bar_len - filled)
            print(f"      [{bar}] {int(s['progress'] * 100):3d}%  {s['state']:<10} {s['stage']}")
            last = key
        if s["state"] in ("complete", "error"):
            return s
        time.sleep(0.05)
    return c.get(f"/api/kb/status/{doc_id}").json()


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="kb_frontend_demo_"))
    store = tmp / "store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("demo store\n", encoding="utf-8")

    # Point the app's KB singletons at the temp store.
    config.KB_STORE_DIR = store
    config.KB_INDEX_DIR = store / "index"
    config.KB_ORIGINALS_DIR = store / "originals"
    kb_service.reset()
    retrieve.reset()
    ingest.reset_progress()

    from backend.main import app

    rule("OFFLINE AI -- Knowledge Base frontend flow (mock mode)")
    print(f"  EXECUTION_MODE : {config.EXECUTION_MODE}")
    print(f"  store          : {store}")
    print("  Driving the exact /api/kb/* calls frontend/js/kb.js makes.")

    try:
        with TestClient(app) as c:
            # 1. Initial (empty) list -- the page's empty state.
            rule("1. Open the page -> GET /api/kb/list (empty state)")
            listing = c.get("/api/kb/list").json()
            print(f"  documents: {listing['documents']}  (page shows the empty message)")

            # 2 + 3. Upload each sample and poll its progress.
            rule("2/3. Upload each file -> POST /api/kb/add, then poll status")
            doc_ids = []
            for name, ctype, maker in SAMPLES:
                data = maker()
                r = c.post("/api/kb/add", files={"file": (name, data, ctype)})
                if r.status_code != 200:
                    print(f"  ! {name}: {r.status_code} {r.text}")
                    continue
                doc = r.json()["document"]
                doc_ids.append(doc["doc_id"])
                label = "Open" if doc["openable_in_tab"] else "Download"
                print(
                    f"\n  + {name}  ({doc['media_type']}, {human_size(doc['size_bytes'])})"
                    f"  -> queued  [button: {label}]"
                )
                final = poll_to_done(c, doc["doc_id"])
                print(
                    f"      => {final['state'].upper()} "
                    f"({final['num_chunks']} chunk(s))"
                )

            # 4. The managed list the page renders.
            rule("4. Managed list -> GET /api/kb/list  (name / type / size / status)")
            listing = c.get("/api/kb/list").json()
            print(f"  {'NAME':<18}{'TYPE':<10}{'SIZE':<10}{'STATUS':<12}ACTION")
            print(f"  {'-' * 62}")
            for d in listing["documents"]:
                action = "Open" if d["openable_in_tab"] else "Download"
                print(
                    f"  {d['original_filename']:<18}{d['media_type']:<10}"
                    f"{human_size(d['size_bytes']):<10}{d['status']:<12}{action}"
                )
            print(f"\n  stats: {listing['stats']}")

            # 5. Open an original (the "Open" button -> new tab).
            rule("5. Open an original -> GET /api/kb/file/{doc_id}")
            first = listing["documents"][0]
            served = c.get(first["url"])
            print(
                f"  GET {first['url']}  ->  {served.status_code} "
                f"{served.headers.get('content-type')}  "
                f"({len(served.content)} bytes)"
            )
            print(f"  content-disposition: {served.headers.get('content-disposition')}")

            # 6. Delete one, then clear the rest.
            rule("6. Delete one item, then Clear Knowledge Base")
            victim = listing["documents"][0]
            dr = c.delete(f"/api/kb/{victim['doc_id']}")
            print(f"  DELETE {victim['original_filename']}  ->  {dr.json()}")
            print(f"  remaining: {len(c.get('/api/kb/list').json()['documents'])} item(s)")

            cr = c.post("/api/kb/clear")
            print(f"  POST /api/kb/clear  ->  {cr.json()}")
            after = c.get("/api/kb/list").json()["documents"]
            print(f"  list after Clear: {after}  (page shows the empty message)")
            assert after == [], "list should be empty after Clear"

        # 7. Restart -> a fresh lifespan wipes the store on startup.
        rule("7. Server restart -> KB wiped on start/stop")
        # Re-add one item in a fresh lifespan, then reopen to prove the wipe.
        with TestClient(app) as c:
            c.post("/api/kb/add", files={"file": ("ghost.txt", b"data", "text/plain")})
            print(f"  before restart: {len(c.get('/api/kb/list').json()['documents'])} item(s)")
        with TestClient(app) as c:
            after_restart = c.get("/api/kb/list").json()["documents"]
            print(f"  after restart : {after_restart}  (empty -- nothing survives)")
            assert after_restart == [], "KB should be empty after a restart"

        rule("DONE -- every frontend action worked against the live backend")
        print("  upload+progress, list, open/download, delete, clear, restart-wipe: OK")
        return 0
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
