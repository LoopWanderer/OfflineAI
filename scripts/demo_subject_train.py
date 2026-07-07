"""demo_subject_train.py -- the Task 2.7 mock-mode acceptance demo.

Narrates the whole `01_PROJECT_DESIGN.md` §4.4 Custom-Subject journey end to
end in the sandbox (EXECUTION_MODE="mock" -- no GPU, no weights, no FluxGym):

    upload 10 images -> VLM auto-captions (memory-guarded, unique trigger
    token) -> the MANDATORY caption review (this script edits one caption,
    exactly like a user would) -> train (the mock FluxGym subprocess emits
    kohya-shaped progress the orchestrator parses live) -> the exclusive-GPU
    lock demonstrably refuses another product mid-run -> the .safetensors
    lands in the shared loras/ store with its sidecar -> download.

Run from the repo root:

    python scripts/demo_subject_train.py

Everything it drives is the REAL app: the FastAPI routes via TestClient, the
real Model Manager (exclusive lock), the real subprocess launch + stdout
parsing against scripts/mock_fluxgym.py. On the production machine the same
flow runs with `OFFLINE_AI_EXECUTION_MODE=real` (Phase 8, DV-103...DV-110).
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import time
from pathlib import Path

# Repo root on sys.path (mirrors the other scripts/demo_*.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep the demo self-contained: LoRA store + runs dir in a temp folder, and a
# small per-step delay so the loss curve visibly advances while we poll.
_tmp = tempfile.mkdtemp(prefix="offline_ai_demo_train_")
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", str(Path(_tmp) / "loras"))
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", str(Path(_tmp) / "training_runs"))
os.environ.setdefault("OFFLINE_AI_FLUXGYM_MOCK_STEP_DELAY_S", "0.05")
os.environ.setdefault(
    "OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRESETS",
    '{"person": {"network_dim": 16, "learning_rate": "8e-4", '
    '"max_train_epochs": 4, "num_repeats": 10, "resolution": 512}}',
)

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, model_manager  # noqa: E402
from backend.main import app  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

client = TestClient(app)
OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "subject_train"


def say(text: str) -> None:
    print(f"\n=== {text}")


def training_photo(index: int) -> str:
    """A labelled synthetic 'photo' of the subject (stands in for the user's
    10-30 uploads)."""
    colours = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#f39c12",
               "#16a085", "#d35400", "#7f8c8d", "#2c3e50", "#e91e63"]
    image = Image.new("RGB", (256, 256), colours[index % len(colours)])
    draw = ImageDraw.Draw(image)
    draw.ellipse([88, 48, 168, 128], fill="#f5d7b2")  # a face-ish blob
    draw.rectangle([98, 128, 158, 220], fill="#334455")  # a torso-ish blob
    draw.text((10, 232), f"subject photo #{index + 1}", fill="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def poll(job_id: str, *, every: float = 0.25, show_loss: bool = False) -> dict:
    """Poll the shared job endpoint like the frontend does, printing phases."""
    last_phase = ""
    while True:
        job = client.get(f"/api/image_studio/job/{job_id}").json()
        if job["phase"] != last_phase:
            last_phase = job["phase"]
            extra = ""
            if show_loss and job["meta"].get("loss") is not None:
                extra = f"  [loss_history: {len(job['meta'].get('loss_history', []))} pts]"
            print(f"    {job['progress'] * 100:5.1f}%  {job['phase']}{extra}")
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(every)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    say("Task 2.7 demo -- Custom Subject trainer (FluxGym + VLM captioning), mock mode")
    print(f"    EXECUTION_MODE={config.EXECUTION_MODE}, fluxgym mode={config.component_mode('fluxgym')}")
    print(f"    LoRA store: {config.IMAGE_STUDIO_LORAS_DIR}")

    manager = model_manager.get_manager()
    photos = [training_photo(i) for i in range(10)]

    # -- 1. auto-caption (loads the VLM through the Model Manager) -----------
    say("1) POST /subject/caption -- VLM auto-captions 10 photos (memory-guarded)")
    response = client.post(
        "/api/image_studio/subject/caption",
        json={"kind": "person", "name": "Marco", "images": photos},
    )
    response.raise_for_status()
    print(f"    models resident during captioning: {manager.status()['loaded_models']}")
    cap_job = poll(response.json()["id"])
    assert cap_job["status"] == "complete", cap_job["error"]
    trigger = cap_job["meta"]["trigger_word"]
    captions = cap_job["meta"]["captions"]
    print(f"    unique trigger token: {trigger}")
    print(f"    caption[0]: {captions[0][:96]}...")

    # -- 2. the mandatory review step ----------------------------------------
    say("2) Caption review (mandatory) -- the user edits caption #3 in the table")
    captions[3] = f"{trigger} a portrait photo, edited by the reviewer, studio light"
    print(f"    caption[3] is now: {captions[3]}")

    # -- 3. train -------------------------------------------------------------
    say("3) POST /subject/train -- FluxGym (mock subprocess), exclusive GPU lock")
    response = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "person", "name": "Marco", "trigger_word": trigger,
              "images": photos, "captions": captions},
    )
    response.raise_for_status()
    train_id = response.json()["id"]
    print(f"    exclusive lock holder: {manager.exclusive_product()}")

    # While it runs: every OTHER product's load is refused with a readable 503.
    blocked = client.post("/api/image_studio/generate", json={"prompt": "a fox"})
    print(f"    a Generate submit mid-run -> HTTP {blocked.status_code}: "
          f"{blocked.json()['detail'][:88]}...")
    assert blocked.status_code == 503

    train_job = poll(train_id, show_loss=True)
    assert train_job["status"] == "complete", train_job["error"]
    meta = train_job["meta"]
    history = meta["loss_history"]
    print(f"    parsed {meta['total_steps']} steps / {meta['epochs']} epochs from the "
          f"trainer's stdout; loss {history[0][1]:.3f} -> {history[-1][1]:.3f} "
          f"({len(history)} curve points)")
    print(f"    lock after completion: {manager.exclusive_product()} "
          f"(models: {manager.status()['loaded_models']})")

    # -- 4. the shared store + download ---------------------------------------
    say("4) The shared loras/ store + download")
    loras = client.get("/api/image_studio/subject/loras").json()["loras"]
    entry = loras[0]
    print(f"    store lists: {entry['id']} (label={entry['label']}, "
          f"trigger={entry['trigger_word']}, {entry['size_bytes']} bytes)")
    download = client.get(meta["download_url"])
    download.raise_for_status()
    target = OUT_DIR / entry["filename"]
    target.write_bytes(download.content)
    print(f"    downloaded {len(download.content)} bytes -> {target}")

    # -- 5. wipe-survival ------------------------------------------------------
    say("5) Session wipe (leaving the page) does not orphan the run")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    still = client.get(f"/api/image_studio/job/{train_id}")
    status = client.get("/api/image_studio/subject/train/status").json()
    print(f"    job poll after wipe: HTTP {still.status_code}; "
          f"train/status re-attaches to job {status['job']['id']} (active={status['active']})")
    assert still.status_code == 200

    say("Done. On the GPU machine the identical flow runs with "
        "OFFLINE_AI_EXECUTION_MODE=real (docs/FLUXGYM_SETUP.md; DV-103...DV-110).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
