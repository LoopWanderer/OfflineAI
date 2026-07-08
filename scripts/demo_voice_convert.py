"""demo_voice_convert.py -- the Task 5.4 mock-mode acceptance demo.

Narrates the whole `01_PROJECT_DESIGN.md` §5.4 Convert Voice journey end to end
in the sandbox (EXECUTION_MODE="mock" -- no GPU, no weights, no RVC):

    the voice-model library starts empty -> import a (placeholder) pretrained
    voice -> convert a clip in SPEECH mode AND SINGING mode (the Speech/Singing
    toggle switches the RMVPE pitch profile + index rate; the two outputs are
    audibly different) -> train-a-voice (the mock RVC subprocess emits
    RVC-shaped preprocess/extract/epoch/loss lines the orchestrator parses
    live; it holds the GPU exclusively, which demonstrably refuses another
    product mid-run) -> the trained .pth + .index land in the library ->
    convert with the freshly-trained model -> download it.

Run from the repo root:

    python scripts/demo_voice_convert.py

Everything it drives is the REAL app: the FastAPI routes via TestClient, the
real Model Manager (service load + the exclusive training lock), the real
subprocess launch + stdout parsing against scripts/mock_rvc_train.py, the real
voice-model library on disk. On the production machine the same flow runs with
`OFFLINE_AI_EXECUTION_MODE=real` (Phase 8, DV-194...DV-201). The output WAVs +
the downloaded model are written under scripts/_demo_out/voice_convert/.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

# Repo root on sys.path (mirrors the other scripts/demo_*.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep the demo self-contained: the voice-model library + training-runs dir in
# a temp folder, a small per-step delay so the loss curve visibly advances, and
# a short (2-epoch) training run so the whole demo finishes in a few seconds.
_tmp = tempfile.mkdtemp(prefix="offline_ai_demo_rvc_")
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_VOICE_MODELS_DIR", str(Path(_tmp) / "voice_models"))
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_TRAIN_RUNS_DIR", str(Path(_tmp) / "training_runs"))
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", "0.03")
os.environ.setdefault("OFFLINE_AI_AUDIO_STUDIO_TRAIN_PRESET", '{"total_epochs": 4}')

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager  # noqa: E402
from backend.main import app  # noqa: E402
from backend.products.audio_studio import audio_io, jobs  # noqa: E402

client = TestClient(app)
OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "voice_convert"


def say(text: str) -> None:
    print(f"\n=== {text}")


def wav_data_url(seconds: float = 1.2, *, sample_rate: int = 16000) -> str:
    data = audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate)
    return audio_io.audio_bytes_to_data_url(data, "audio/wav")


def pth_data_url() -> str:
    """A minimal but valid torch `.pth` (a ZIP archive) as a data URL -- what
    the import endpoint validates + stores."""
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("model/data.pkl", b"\x80\x04}\x94.")
        zf.writestr("model/version", "3\n")
    return "data:application/octet-stream;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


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
    import struct

    samples = struct.unpack("<%dh" % (len(frames) // 2), frames)
    crossings = sum(1 for i in range(1, len(samples)) if samples[i - 1] < 0 <= samples[i])
    seconds = len(samples) / rate
    return crossings / seconds if seconds else 0.0


def poll(job_id: str, *, every: float = 0.15, show_loss: bool = False) -> dict:
    while True:
        job = client.get(f"/api/audio_studio/job/{job_id}").json()
        extra = ""
        if show_loss and "epoch" in job["meta"]:
            extra = f"  [epoch {job['meta'].get('epoch')}/{job['meta'].get('epochs')}, loss {job['meta'].get('loss')}]"
        print(f"    {job['progress'] * 100:5.1f}%  {job['phase']}{extra}")
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(every)


def convert(mode: str, clip: str, voice_model_id: str, label: str) -> dict:
    resp = client.post(
        "/api/audio_studio/convert",
        json={"mode": mode, "audio": clip, "voice_model_id": voice_model_id},
    )
    resp.raise_for_status()
    job = poll(resp.json()["id"])
    manager = model_manager.get_manager()
    print(f"    -> {label}: {job['phase']}")
    print(f"       resident during convert: {manager.status()['loaded_models']} "
          f"(~{manager.estimated_vram_gb():.1f}GB)")
    return job


def main() -> int:
    say("Task 5.4 -- Voice / singing conversion (RVC), mock-mode acceptance demo")
    print(f"    EXECUTION_MODE={config.EXECUTION_MODE}, rvc mode={config.component_mode('rvc')}")
    print(f"    voice-model library: {config.AUDIO_STUDIO_VOICE_MODELS_DIR}")
    manager = model_manager.get_manager()
    manager.release_all()

    # -- 1. the library starts empty -----------------------------------------
    say("1. The voice-model library starts empty")
    print(f"    {client.get('/api/audio_studio/voice_models').json()}")

    # -- 2. import a pretrained voice ----------------------------------------
    say("2. Import a pretrained voice model (.pth) -- the 'use-pretrained' path")
    imported = client.post(
        "/api/audio_studio/voice_models/import",
        json={"name": "Pretrained Alto", "pth": pth_data_url(),
              "index": "data:application/octet-stream;base64," + base64.b64encode(b"IVFlmock").decode(),
              "mode": "singing"},
    ).json()
    print(f"    imported: {imported['id']} (has_index={imported['has_index']}, source={imported['source']})")

    # -- 3. convert: Speech vs Singing (the toggle) --------------------------
    say("3. Convert one clip in SPEECH then SINGING mode (the Speech/Singing toggle)")
    clip = wav_data_url()
    speech = convert("speech", clip, imported["id"], "speech conversion")
    singing = convert("singing", clip, imported["id"], "singing conversion")
    sp, si = speech["meta"], singing["meta"]
    print(f"    speech : f0={sp['f0_method']}, index_rate={sp['index_rate']}  -> {tone_hz(speech['audio']['data_url']):.0f} Hz tone")
    print(f"    singing: f0={si['f0_method']}, index_rate={si['index_rate']} (tuned higher) -> {tone_hz(singing['audio']['data_url']):.0f} Hz tone")
    assert si["index_rate"] > sp["index_rate"], "singing should use a tuned higher index rate"
    save_wav(speech["audio"]["data_url"], "convert_speech.wav")
    save_wav(singing["audio"]["data_url"], "convert_singing.wav")
    print("    (both written under scripts/_demo_out/voice_convert/ -- audibly different)")

    # -- 4. train-a-voice: the exclusive-GPU job -----------------------------
    say("4. Train a voice (mock RVC subprocess) -- a long-running EXCLUSIVE-GPU job")
    dataset = [wav_data_url(0.4) for _ in range(3)]
    start = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "My Trained Voice", "dataset": dataset, "mode": "singing"},
    )
    start.raise_for_status()
    train_job_id = start.json()["id"]
    print(f"    exclusive lock holder: {manager.exclusive_product()}")

    # The exclusive lock refuses another product's load mid-run.
    blocked = client.post(
        "/api/audio_studio/convert",
        json={"mode": "speech", "audio": clip, "voice_model_id": imported["id"]},
    )
    print(f"    a Convert submit mid-training -> HTTP {blocked.status_code}: "
          f"{blocked.json()['detail'][:70]}...")

    train = poll(train_job_id, show_loss=True)
    assert train["status"] == "complete", train["error"]
    tm = train["meta"]
    print(f"    parsed {tm['epochs']} epochs from the RVC subprocess; final loss {tm.get('final_loss')}")
    print(f"    lock after completion: {manager.exclusive_product()} (released)")
    print(f"    published: {tm['voice_model_id']} (has_index={tm['has_index']})")

    # -- 5. the trained model converts ---------------------------------------
    say("5. The freshly-trained model converts (Done-when: 'its model converts')")
    trained = convert("singing", clip, tm["voice_model_id"], "conversion with the trained voice")
    save_wav(trained["audio"]["data_url"], "convert_trained.wav")

    # -- 6. the library now lists both; download the trained .pth ------------
    say("6. The library lists both voices; download the trained model")
    for m in client.get("/api/audio_studio/voice_models").json()["voice_models"]:
        print(f"    - {m['id']} (label={m['label']}, source={m['source']}, has_index={m['has_index']})")
    dl = client.get(tm["download_url"])
    target = save_wav("data:x;base64," + base64.b64encode(dl.content).decode(), "trained_voice.pth")
    print(f"    downloaded {len(dl.content)} bytes -> {target}")

    # -- 7. leaving the product unloads the conversion engine ----------------
    say("7. Leaving Audio Studio unloads the RVC engine (exit-wipe)")
    client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    print(f"    resident after wipe: {manager.status()['loaded_models']} "
          f"(~{manager.estimated_vram_gb():.1f}GB)")

    say("Done -- both conversion modes produced output, a training run completed "
        "and its model converted, VRAM returned to baseline.")
    print(f"    demo outputs: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
