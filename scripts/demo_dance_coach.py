"""Task 6.6 mock-mode demo: Atelier -> Dance Coach, end to end.

Run from the repo root:

    python scripts/demo_dance_coach.py

Reproduces the Task-6.6 manual test in the sandbox (`EXECUTION_MODE="mock"`):
"two short clips of the same simple movement (one good match, one deliberately
off)". It drives the exact `/api/atelier/dance_coach/*` calls
`frontend/js/atelier_dance_coach.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network):

  1. Build a DEMO reference (a simple synthetic "both arms raise" movement whose
     coloured markers the mock pose estimator recovers -- MediaPipe fidelity on a
     real recorded video is the one Phase-8 ledger row).
  2. Score a GOOD attempt (a faithful take)  -> a clearly HIGH score.
  3. Score an OFF attempt (a planted left-arm lag + offset) -> a clearly LOWER
     score whose per-limb feedback NAMES the left arm.
  4. Save the skeleton OVERLAY clips for playback.
  5. Generate a practice beat (ACE-Step) and ask the instruction chat for a step.

Logging is turned up so the Model Manager's ENGINE HAND-OFFS are visible: pose
tracking (CPU ~0 GPU) runs, then the practice-music engine SWAPS in. Never two
Dance engines co-resident.

Only real MediaPipe/MimicMotion/ACE-Step QUALITY + VRAM are Phase-8 ledger rows
(docs/DEFERRED_VERIFICATION.md, DV-239..DV-243).

Writes the reference clip, both attempt clips, both overlays, and the practice
WAV to a temp dir and prints the paths so you can open them.
"""

from __future__ import annotations

import base64
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.dance_coach import jobs  # noqa: E402

BASE = "/api/atelier/dance_coach"


def _save(data_url: str, path: Path) -> Path:
    _header, b64 = data_url.split(",", 1)
    path.write_bytes(base64.b64decode(b64))
    return path


def _wait(client: TestClient, job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60), "job did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


def main() -> int:
    # No real GPU meter in the sandbox -> the Model Manager's VRAM estimate.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    client = TestClient(__import__("backend.main", fromlist=["app"]).app)
    manager = model_manager.get_manager()
    out = Path(tempfile.mkdtemp(prefix="dance_demo_"))
    print(f"\n=== Dance Coach mock-mode demo -> {out} ===\n")

    cfg = client.get(f"{BASE}/config").json()
    print("Honest note:", cfg["honest_note"])
    print("Pose backend:", cfg["pose_backend"], "| MimicMotion:", cfg["mimicmotion"]["reason"])
    print("Demo movements:", [m["id"] for m in cfg["demo_movements"]])

    # 1) DEMO reference -----------------------------------------------------
    print("\n-- 1) Build the reference (demo 'arm_raise') --")
    ref = _wait(client, client.post(f"{BASE}/reference/demo", json={"movement": "arm_raise"}).json()["id"])
    assert ref["status"] == "complete", ref
    reference = ref["result"]["reference"]
    ref_id = reference["id"]
    _save(reference["clip"]["data_url"], out / "reference.gif")
    print("   reference:", reference["summary"], "-> reference.gif")

    # 2) GOOD attempt -------------------------------------------------------
    print("\n-- 2) Score a GOOD attempt --")
    good = _wait(client, client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "good"}}).json()["id"])
    g = good["result"]["report"]
    _save(good["result"]["overlay"]["data_url"], out / "overlay_good.gif")
    print(f"   GOOD score: {g['score']}/100 -- {g['summary']}")
    print("   guidance:", g["guidance"])

    # 3) OFF attempt --------------------------------------------------------
    print("\n-- 3) Score a DELIBERATELY OFF attempt (planted left-arm lag) --")
    off = _wait(client, client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "off"}}).json()["id"])
    o = off["result"]["report"]
    _save(off["result"]["overlay"]["data_url"], out / "overlay_off.gif")
    _save(off["result"]["attempt_clip"]["data_url"], out / "attempt_off.gif")
    print(f"   OFF score: {o['score']}/100 -- {o['summary']}")
    print("   planted limb:", off["result"]["planted"].get("limb"))
    print("   top limb:", o["limbs"][0]["limb"], "->", o["limbs"][0]["guidance"])
    for limb in o["limbs"]:
        flag = "!" if limb["flagged"] else " "
        print(f"     [{flag}] {limb['label']:10s} Δ={limb['position_delta']:.2f} lag={limb['lag_s']:+.2f}s")

    gap = g["score"] - o["score"]
    print(f"\n   >>> MATCH GAP: good {g['score']} vs off {o['score']} = {gap:.1f} points"
          f" ({'PASS' if gap > 20 and o['limbs'][0]['limb'] == off['result']['planted']['limb'] else 'CHECK'})")

    # 4) Practice music -----------------------------------------------------
    print("\n-- 4) Generate a practice beat (ACE-Step) --")
    music = _wait(client, client.post(f"{BASE}/music", json={"preset": "practice_120", "duration_s": 12}).json()["id"])
    song = music["result"]["song"]
    _save(song["data_url"], out / "practice.wav")
    print(f"   practice track: {music['result']['preset_name']} ({music['result']['duration_s']}s,"
          f" backend={music['result']['backend']}) -> practice.wav")

    # 5) Instruction chat ---------------------------------------------------
    print("\n-- 5) Ask the instructor 'teach me the basic step of salsa' --")
    with client.stream("POST", f"{BASE}/chat", json={"message": "teach me the basic step of salsa"}) as resp:
        tokens = "".join(chunk for chunk in resp.iter_text())
    got = tokens.count("token")
    print(f"   streamed {got} SSE token event(s) of text guidance")

    print(f"\n   Model Manager estimated VRAM now: {manager.estimated_vram_gb():.2f} GB")
    print(f"\n=== Done. Open the clips/WAV in {out} ===")
    print("    reference.gif, overlay_good.gif, overlay_off.gif, attempt_off.gif, practice.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
