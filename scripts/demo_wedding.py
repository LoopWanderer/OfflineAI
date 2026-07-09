"""Task 6.5 mock-mode demo: Atelier -> Wedding, end to end.

Run from the repo root:

    python scripts/demo_wedding.py

Reproduces the Task-6.5 manual test in the sandbox (`EXECUTION_MODE="mock"`):
one checklist, one invitation, one retouched photo, and one 60s song -- plus the
guest-list CSV round-trip, the planner chat, and (capability permitting) the
MuseTalk talking-photo keepsake. It drives the exact `/api/atelier/wedding/*`
calls `frontend/js/atelier_wedding.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network).

Logging is turned up so the Model Manager's ENGINE HAND-OFFS -- the Task-6.5
"Model Manager logs show clean engine hand-offs" evidence -- are visible: the
VLM plans, Flux draws the invitation then RELEASES, the reused Image Studio
recipe retouches then RELEASES, ACE-Step composes the song, and (for the
keepsake) XTTS speaks the line then SWAPS OUT before MuseTalk loads. Never two
engines co-resident.

Every heavy call goes through an ALREADY-BUILT product service / shared engine
API; the only new integration is MuseTalk. Only real engine QUALITY + the
MuseTalk pack are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md,
DV-233..DV-238).

Writes the invitation PNG, the retouched photo, the song WAV, and the keepsake
clip to a temp dir and prints the paths so you can open them.
"""

from __future__ import annotations

import base64
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.wedding import jobs  # noqa: E402

BASE = "/api/atelier/wedding"


def _png_data_url(w=512, h=512, color=(190, 165, 140)) -> str:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _save(data_url: str, path: Path) -> Path:
    header, b64 = data_url.split(",", 1)
    path.write_bytes(base64.b64decode(b64))
    return path


def main() -> int:
    # No real GPU meter in the sandbox -> the Model Manager's VRAM estimate.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    client = TestClient(__import__("backend.main", fromlist=["app"]).app)
    manager = model_manager.get_manager()
    out = Path(tempfile.mkdtemp(prefix="wedding_demo_"))

    def wait(job):
        assert jobs.join(job["id"], 60), "job timed out"
        return client.get(f"{BASE}/job/{job['id']}").json()

    print("\n=== GET /config ===")
    cfg = client.get(f"{BASE}/config").json()
    print("  plan kinds :", [k["id"] for k in cfg["plan_kinds"]])
    print("  invite     :", [s["id"] for s in cfg["invite_styles"]])
    print("  photo      :", [p["id"] for p in cfg["photo_presets"]])
    print("  music      :", [m["id"] for m in cfg["music_presets"]])
    print("  keepsake   :", cfg["talking_photo"])

    print("\n=== PLAN: one checklist (VLM) ===")
    plan = wait(client.post(f"{BASE}/plan", json={
        "kind": "checklist", "couple": "Alex & Sam", "notes": "outdoor ceremony, ~120 guests, modest budget",
    }).json())
    p = plan["result"]["plan"]
    print(f"  authored '{p['title']}' ({len(p['sections'])} sections, backend={plan['meta']['backend']})")
    print(f"  first section: {p['sections'][0]['title']}")

    print("\n=== PLANNER CHAT (KB-grounded, SSE) ===")
    chat = client.post(f"{BASE}/chat", json={"message": "What should we prioritise 3 months out?"})
    import json as _json
    import re as _re
    tokens = [_json.loads(m)["token"] for m in _re.findall(r"data: (\{.*?\})", chat.text) if '"token"' in m]
    print("  planner:", ("".join(tokens))[:120], "…")

    print("\n=== GUEST LIST CSV in/out ===")
    csv = "name,email,party size,rsvp\nAlex Kim,alex@x.com,2,yes\nSam Lee,sam@x.com,1,no\nJordan Fox,,3,pending\n"
    g = client.post(f"{BASE}/guests/import", json={"csv": csv}).json()
    print("  imported:", g["stats"])
    exported = client.get(f"{BASE}/guests/export").json()
    csv_path = _save(exported["data_url"], out / "guest_list.csv")
    print("  exported ->", csv_path)

    print("\n=== INVITE: one invitation (Flux + Pillow) ===")
    invite = wait(client.post(f"{BASE}/invitation", json={
        "couple_names": "Alex & Sam", "date": "June 6, 2026", "time": "4:00 PM",
        "venue": "The Garden Terrace", "style": "floral", "rsvp": "RSVP by May 1",
    }).json())
    inv_path = _save(invite["result"]["invitation"]["data_url"], out / "invitation.png")
    print(f"  {invite['result']['style_name']} invitation -> {inv_path}")

    print("\n=== PHOTOS: one retouched photo (reused Image Studio recipe) ===")
    photo = wait(client.post(f"{BASE}/photo", json={"preset": "restore", "image": _png_data_url()}).json())
    ext = "png" if photo["result"]["photo"]["filename"].endswith("png") else photo["result"]["photo"]["filename"].split(".")[-1]
    photo_path = _save(photo["result"]["photo"]["data_url"], out / f"retouched.{ext}")
    print(f"  passes={photo['result']['passes']} (base-independent={photo['result']['base_independent']}) -> {photo_path}")

    print("\n=== MUSIC: one 60s song (ACE-Step) ===")
    song = wait(client.post(f"{BASE}/music", json={"preset": "first_dance", "duration_s": 60}).json())
    song_path = _save(song["result"]["song"]["data_url"], out / "first_dance.wav")
    print(f"  {song['result']['preset_name']} ~{song['result']['duration_s']}s -> {song_path}")

    print("\n=== KEEPSAKES: talking photo (XTTS -> MuseTalk) ===")
    cap = client.get(f"{BASE}/keepsake/capability").json()
    if cap.get("available"):
        keep = wait(client.post(f"{BASE}/keepsake", json={
            "portrait": _png_data_url(400, 520), "text": "We are so happy you are here!", "language": "en",
        }).json())
        r = keep["result"]
        clip_path = _save(r["keepsake"]["data_url"], out / r["keepsake"]["filename"])
        print(f"  {r['backend']} keepsake (voice={r['voice_source']}, {r['frames']} frames, ~{r['seconds']}s) -> {clip_path}")
    else:
        print("  gated off:", cap.get("reason"))

    print("\n=== Leave the sub-module (unload + wipe) ===")
    client.post("/api/atelier/switch", json={"from_module": "wedding", "to_module": None})
    print(f"  estimated VRAM now {manager.estimated_vram_gb():.2f}GB (baseline)")

    print(f"\nAll outputs in: {out}")
    print("Manual test satisfied: one checklist, one invitation, one retouched photo, one 60s song.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
