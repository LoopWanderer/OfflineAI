"""Task 6.7 mock-mode demo: Atelier -> Acting Coach, end to end.

Run from the repo root:

    python scripts/demo_acting_coach.py

Reproduces the Task-6.7 manual test in the sandbox (`EXECUTION_MODE="mock"`): "a
6-line two-hander scene". It drives the exact `/api/atelier/acting_coach/*` calls
`frontend/js/atelier_acting_coach.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network):

  1. GENERATE a 6-line two-hander from a premise (the VLM scene author -- mock
     builds a coherent scene; real Qwen writes it on the GPU machine).
  2. START the run-through as one character, assigning a distinct VOICE to the
     scene partner and an INTENDED delivery (emotion + pace) to two of the user's
     lines.
  3. Walk the scene turn by turn: each CUE line is VOICED (XTTS), each USER line
     is "recorded" (a real short WAV) + transcribed (whisper) to ADVANCE via the
     fuzzy match, with the per-line DELIVERY FEEDBACK (speech-emotion + pacing)
     reported as objective signals vs the intended delivery.
  4. Print the honest note and the per-line feedback panel.

Logging is turned up so the Model Manager's ENGINE HAND-OFFS are visible: the VLM
authors, then XTTS voices a cue, then whisper transcribes, then the small SER/FER
classifiers swap in -- never two Acting engines co-resident.

Only real wav2vec2/ViT emotion accuracy, real faster-whisper transcription, and
VRAM are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-244..DV-248).

Writes each cue clip + each recording to a temp dir and prints the paths.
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

from backend import idle_policy, model_manager, resource_monitor, session  # noqa: E402
from backend.products.atelier.acting_coach import delivery_feedback as df, jobs  # noqa: E402
from backend.products.audio_studio import audio_io  # noqa: E402

BASE = "/api/atelier/acting_coach"


def _save(data_url: str, path: Path) -> Path:
    _header, b64 = data_url.split(",", 1)
    path.write_bytes(base64.b64decode(b64))
    return path


def _wav_url(duration_s: float) -> str:
    return "data:audio/wav;base64," + base64.b64encode(
        audio_io.write_tone_wav_bytes(duration_s, silent=True)
    ).decode()


def _wait(client: TestClient, job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60), "job did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


def main() -> int:
    # Clean app-wide singletons so the demo is reproducible.
    monkey = getattr(resource_monitor, "_query_gpu_vram_via_pynvml", None)
    if monkey is not None:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()
    df.reset_classifiers()

    from backend.main import app

    client = TestClient(app)
    out = Path(tempfile.mkdtemp(prefix="acting_demo_"))

    cfg = client.get(f"{BASE}/config").json()
    print("=== Atelier -> Acting Coach (mock mode) ===")
    print(f"   voices: {[v['id'] for v in cfg['voices']]}")
    print(f"   honest note: {cfg['honest_note']}")
    print(f"   backends: vlm={cfg['vlm_backend']} whisper={cfg['whisper_backend']} "
          f"classifiers={cfg['classifier_backend']}")

    # 1) GENERATE a 6-line two-hander ---------------------------------------
    print("\n-- 1) Generate a 6-line two-hander scene --")
    j = client.post(f"{BASE}/script/generate", json={
        "premise": "a confession on a rooftop at midnight",
        "user_character": "ALEX", "other_character": "SAM", "n_lines": 6,
    }).json()
    gen = _wait(client, j["id"])
    script = gen["result"]["script"]
    print(f"   scene '{script['title']}' -- characters {script['characters']}, "
          f"{len(script['lines'])} lines (backend={gen['meta']['backend']})")
    for ln in script["lines"]:
        print(f"     L{ln['index']} {ln['character']}: {ln['text']}")

    # 2) START the run-through ----------------------------------------------
    print("\n-- 2) Start as ALEX; SAM voiced 'deep_male'; intended delivery on 2 lines --")
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ALEX",
        "voices": {"SAM": "deep_male"},
        "intents": {"1": {"emotion": "angry", "pace": "fast"},
                    "3": {"emotion": "sad", "pace": "slow"}},
        "camera_enabled": False,
    }).json()["scene"]
    sid = scene["id"]
    print(f"   run-through {sid}: {scene['line_count']} lines, you play ALEX")

    # 3) Walk the scene turn by turn ----------------------------------------
    print("\n-- 3) Scene run-through (cue audio -> record -> advance) --")
    feedback_panel = []
    for _ in range(20):
        st = client.get(f"{BASE}/scene/{sid}").json()["scene"]
        if st["done"]:
            break
        cur = st["current"]
        if cur["kind"] == "cue":
            res = _wait(client, client.post(f"{BASE}/scene/{sid}/cue").json()["id"])["result"]
            clip = _save(res["audio"]["data_url"], out / f"cue_{cur['index']}.wav")
            print(f"   [CUE ] L{cur['index']} {cur['character']} (voice={res['voice']['id']}) "
                  f"-> {clip.name} ({res['audio']['bytes']}B)  \"{cur['text']}\"")
        else:
            # "Record" a real short WAV; the demo hands whisper the expected text
            # (mock whisper cannot hear) + a mock speech-emotion hint so the
            # compare-to-intent path is observable.
            intent = cur.get("intent") or {}
            hint = (intent.get("emotion") or "neutral")
            rec = _save(_wav_url(3.0), out / f"say_{cur['index']}.wav")
            res = _wait(client, client.post(f"{BASE}/scene/{sid}/say", json={
                "audio": _wav_url(3.0), "mock_spoken_text": cur["text"], "ser_hint": hint,
            }).json()["id"])["result"]
            fb = res["feedback"]
            print(f"   [SAY ] L{cur['index']} ALEX matched={res['match']['matched']} "
                  f"(ratio {res['match']['ratio']}) advanced={res['advanced']} -> {rec.name}")
            feedback_panel.append((cur["index"], fb))

    final = client.get(f"{BASE}/scene/{sid}").json()["scene"]
    print(f"\n   run-through {'COMPLETE' if final['done'] else 'INCOMPLETE'} "
          f"(cursor {final['cursor']}/{final['line_count']})")

    # 4) Per-line feedback panel --------------------------------------------
    print("\n-- 4) Per-line delivery feedback (objective signals vs intended) --")
    for index, fb in feedback_panel:
        intended = fb["intended"]
        print(f"   Line {index} (intended: emotion={intended['emotion']}, pace={intended['pace']}):")
        for signal in fb["signals"]:
            print(f"       - {signal}")
    print(f"\n   Honest note: {final['note']}")
    print(f"\n   Model Manager estimated VRAM now: {manager.estimated_vram_gb():.2f} GB")
    print(f"\n=== Done. Cue clips + recordings in {out} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
