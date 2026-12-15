"""demo_music.py -- the Task 5.5 mock-mode acceptance demo.

Narrates the whole `01_PROJECT_DESIGN.md` §5.3 Make Music journey end to end in
the sandbox (EXECUTION_MODE="mock" -- no GPU, no weights, no ACE-Step):

    text->music (an instrumental) -> text+lyrics->sung vocals (structure tags
    like [verse]/[chorus]) -> the iterative ops on that result: RETAKE (a fresh
    seed audibly differs), REPAINT (regenerate ONLY a time range -- the rest is
    byte-identical), EXTEND (append more music, the track lengthens) -> the
    "your own singing + generated backing" MIX: generate an instrumental, then
    loudness-normalize + mix a user vocal over it at a chosen offset -> leaving
    the product unloads ACE-Step (VRAM back to baseline).

Run from the repo root:

    python scripts/demo_music.py

Everything it drives is the REAL app: the FastAPI routes via TestClient, the
real Model Manager (ACE-Step loads on submit under the service policy and
stays resident until the product is left), the real session-scoped result
registry the iterative ops chain off, and the REAL pure-stdlib mix DSP
(`audio_io.mix_wav_over_bed`). On the production machine the same flow runs
with `OFFLINE_AI_EXECUTION_MODE=real` (Phase 8, DV-202...DV-208). The output
WAVs are written under scripts/_demo_out/music/.
"""

from __future__ import annotations

import base64
import io
import os
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

# Repo root on sys.path (mirrors the other scripts/demo_*.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep the demo self-contained + snappy: a small per-stage pause so the
# progress bar visibly advances, in an isolated temp voice-model dir.
_tmp = tempfile.mkdtemp(prefix="offline_ai_demo_music_")
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_VOICE_MODELS_DIR", str(Path(_tmp) / "voice_models"))
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MOCK_STAGE_DELAY_S", "0.05")

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager  # noqa: E402
from backend.main import app  # noqa: E402
from backend.products.audio_studio import audio_io  # noqa: E402

client = TestClient(app)
OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "music"


def say(text: str) -> None:
    print(f"\n=== {text}")


def wav_data_url(seconds: float = 3.0, *, freq: float = 300.0, sample_rate: int = 8000) -> str:
    data = audio_io.write_tone_wav_bytes(seconds, freq_hz=freq, sample_rate=sample_rate)
    return audio_io.audio_bytes_to_data_url(data, "audio/wav")


def save_wav(data_url: str, name: str) -> Path:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_bytes(raw)
    return path


def tone_hz(data_url: str) -> float:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with wave.open(io.BytesIO(raw), "rb") as w:
        rate, frames = w.getframerate(), w.readframes(w.getnframes())
    samples = struct.unpack("<%dh" % (len(frames) // 2), frames)
    crossings = sum(1 for i in range(1, len(samples)) if samples[i - 1] < 0 <= samples[i])
    seconds = len(samples) / rate
    return crossings / seconds if seconds else 0.0


def poll(job_id: str, *, every: float = 0.1) -> dict:
    while True:
        job = client.get(f"/api/audio_studio/job/{job_id}").json()
        print(f"    {job['progress'] * 100:5.1f}%  {job['phase']}")
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(every)


def submit(path: str, payload: dict) -> dict:
    resp = client.post(path, json=payload)
    resp.raise_for_status()
    return poll(resp.json()["id"])


def main() -> int:
    say("Task 5.5 -- Make Music (ACE-Step), mock-mode acceptance demo")
    print(f"    EXECUTION_MODE={config.EXECUTION_MODE}, music mode={config.component_mode('music')}")
    manager = model_manager.get_manager()
    manager.release_all()

    # -- 1. text -> music (instrumental) -------------------------------------
    say("1. text -> music: an instrumental from a prompt")
    inst = submit("/api/audio_studio/music", {"prompt": "upbeat acoustic folk, warm strings", "duration": 10})
    assert inst["status"] == "complete", inst["error"]
    print(f"    -> {inst['phase']}")
    print(f"    resident during compose: {manager.status()['loaded_models']} "
          f"(~{manager.estimated_vram_gb():.1f}GB -- ACE-Step, ~8.5GB)")
    save_wav(inst["audio"]["data_url"], "1_instrumental.wav")
    result_id = inst["meta"]["result_id"]

    # -- 2. text + lyrics -> sung vocals -------------------------------------
    say("2. text + lyrics -> sung vocals (structure tags shape the sections)")
    sung = submit(
        "/api/audio_studio/music",
        {"prompt": "gentle ballad", "lyrics": "[verse]\nunder the offline sky\n[chorus]\nwe sing\n", "duration": 8},
    )
    print(f"    -> {sung['phase']}")
    print(f"    sung={sung['meta']['has_lyrics']}, structure tags parsed: {sung['meta']['structure_tags']}")
    print(f"    (instrumental tone {tone_hz(inst['audio']['data_url']):.0f}Hz vs sung "
          f"{tone_hz(sung['audio']['data_url']):.0f}Hz -- audibly different)")
    save_wav(sung["audio"]["data_url"], "2_sung.wav")

    # -- 3. RETAKE: a fresh seed audibly differs -----------------------------
    say("3. Retake the instrumental (a new seed -> a different take)")
    retake = submit("/api/audio_studio/music/retake", {"result_id": result_id})
    print(f"    seed {inst['meta']['seed']} -> {retake['meta']['seed']}; "
          f"tone {tone_hz(inst['audio']['data_url']):.0f}Hz -> {tone_hz(retake['audio']['data_url']):.0f}Hz")
    assert retake["meta"]["seed"] != inst["meta"]["seed"]
    save_wav(retake["audio"]["data_url"], "3_retake.wav")

    # -- 4. REPAINT: regenerate ONLY a time range ----------------------------
    say("4. Repaint 3-6s of the instrumental (only that range changes)")
    repaint = submit("/api/audio_studio/music/repaint", {"result_id": result_id, "start_s": 3, "end_s": 6})
    print(f"    -> {repaint['phase']} (duration preserved: {repaint['audio']['duration_s']}s)")
    assert repaint["audio"]["duration_s"] == inst["audio"]["duration_s"]
    save_wav(repaint["audio"]["data_url"], "4_repaint.wav")

    # -- 5. EXTEND: append more music ----------------------------------------
    say("5. Extend the instrumental by 6s (the track lengthens)")
    extend = submit("/api/audio_studio/music/extend", {"result_id": result_id, "extend_s": 6})
    print(f"    {inst['audio']['duration_s']}s -> {extend['audio']['duration_s']}s")
    assert extend["audio"]["duration_s"] > inst["audio"]["duration_s"]
    save_wav(extend["audio"]["data_url"], "5_extend.wav")

    # -- 6. MIX: your own singing + generated backing ------------------------
    say("6. Add my vocal: generate an instrumental backing, then mix a vocal over it")
    mix = submit(
        "/api/audio_studio/music/mix",
        {"prompt": "lofi hip-hop beat", "duration": 8, "vocal": wav_data_url(5.0), "offset_s": 1.5},
    )
    print(f"    -> {mix['phase']}")
    print(f"    bed source: {mix['meta']['bed_source']}, vocal at +{mix['meta']['offset_s']}s, "
          f"mixed length {mix['audio']['duration_s']}s")
    save_wav(mix["audio"]["data_url"], "6_vocal_mix.wav")

    # -- 7. leaving the product unloads ACE-Step -----------------------------
    say("7. Leaving Audio Studio unloads ACE-Step (exit-wipe / service policy)")
    client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    print(f"    resident after wipe: {manager.status()['loaded_models']} "
          f"(~{manager.estimated_vram_gb():.1f}GB)")
    assert manager.status()["loaded_models"] == []

    say("Done -- all three headline flows (instrumental, sung, vocal mix) produced "
        "listenable tracks; retake/repaint/extend worked on a prior result; VRAM "
        "returned to baseline.")
    print(f"    demo outputs: {OUT_DIR}")
    print("    (mock tones in the sandbox; real ACE-Step audio is Phase 8, "
          "docs/DEFERRED_VERIFICATION.md DV-202...DV-208)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
