"""demo_subject_infer.py -- the Task 2.8 mock-mode acceptance demo.

Narrates the whole `01_PROJECT_DESIGN.md` §4.2b "Custom Subject -- inference"
flow end to end in the sandbox (EXECUTION_MODE="mock" -- no GPU, no weights,
no ComfyUI): first it runs the Task 2.7 journey (upload -> auto-caption ->
review -> train) to produce a REAL (mock) trained LoRA, then feeds it through
Task 2.8's inference -- proving "a LoRA from Task 2.7 ... generates its
subject" as one continuous pipeline, exactly as `01_PROJECT_DESIGN.md` §4.4
describes it ("...train -> download the LoRA; or upload a LoRA and
generate"). It also covers the two things Task 2.8 adds on top of that:
generating with NO LoRA at all (plain T2I, identical to Generate), and
uploading an EXTERNAL `.safetensors` (standing in for "any downloaded Flux
LoRA") instead of one trained in-app.

Run from the repo root:

    python scripts/demo_subject_infer.py

Everything it drives is the REAL app: the FastAPI routes via TestClient, the
real Model Manager (service-style acquire/swap), the real mock ComfyUI client
(Pillow placeholders labelled with the injected LoRA name + strength), and
the real subprocess launch for training (`scripts/mock_fluxgym.py`). On the
production machine the identical flow runs with
`OFFLINE_AI_EXECUTION_MODE=real` (Phase 8, DV-111...DV-116).
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Repo root on sys.path (mirrors the other scripts/demo_*.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep the demo self-contained: LoRA store + runs dir in a temp folder, and a
# small per-step delay so the loss curve visibly advances while we poll.
_tmp = tempfile.mkdtemp(prefix="offline_ai_demo_subject_infer_")
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", str(Path(_tmp) / "loras"))
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", str(Path(_tmp) / "training_runs"))
os.environ.setdefault("OFFLINE_AI_FLUXGYM_MOCK_STEP_DELAY_S", "0.0")
os.environ.setdefault(
    "OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRESETS",
    '{"person": {"network_dim": 16, "learning_rate": "8e-4", '
    '"max_train_epochs": 2, "num_repeats": 5, "resolution": 512}}',
)

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, model_manager  # noqa: E402
from backend.main import app  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from scripts.mock_fluxgym import write_minimal_safetensors  # noqa: E402

client = TestClient(app)
OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "subject_infer"


def say(text: str) -> None:
    print(f"\n=== {text}")


def training_photo(index: int) -> str:
    colours = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"]
    image = Image.new("RGB", (256, 256), colours[index % len(colours)])
    draw = ImageDraw.Draw(image)
    draw.ellipse([88, 48, 168, 128], fill="#f5d7b2")
    draw.rectangle([98, 128, 158, 220], fill="#334455")
    draw.text((10, 232), f"subject photo #{index + 1}", fill="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def poll(job_id: str, *, every: float = 0.1) -> dict:
    last_phase = ""
    while True:
        job = client.get(f"/api/image_studio/job/{job_id}").json()
        if job["phase"] != last_phase:
            last_phase = job["phase"]
            print(f"    {job['progress'] * 100:5.1f}%  {job['phase']}")
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(every)


def save_result(final: dict, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(final["images"][0]["data_url"].split(",", 1)[1])
    (OUT_DIR / name).write_bytes(data)


def main() -> int:
    say("Task 2.8 demo -- Custom Subject inference (LoRA upload + generate), mock mode")
    print(f"    EXECUTION_MODE={config.EXECUTION_MODE}, comfy mode={config.component_mode('comfy')}")
    print(f"    LoRA store: {config.IMAGE_STUDIO_LORAS_DIR}")
    manager = model_manager.get_manager()

    # -- 0. Train a real (mock) LoRA via the Task 2.7 journey ----------------
    say("0) Task 2.7 warm-up: caption -> review -> train, so we have a REAL trained LoRA")
    photos = [training_photo(i) for i in range(5)]
    cap = client.post(
        "/api/image_studio/subject/caption",
        json={"kind": "person", "name": "Marco", "images": photos},
    )
    cap_job = poll(cap.json()["id"])
    assert cap_job["status"] == "complete", cap_job["error"]
    trigger = cap_job["meta"]["trigger_word"]
    captions = cap_job["meta"]["captions"]
    print(f"    trigger token: {trigger}")

    train = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "person", "name": "Marco", "trigger_word": trigger,
              "images": photos, "captions": captions},
    )
    train_job = poll(train.json()["id"])
    assert train_job["status"] == "complete", train_job["error"]
    trained_lora_id = train_job["meta"]["lora_id"]
    print(f"    trained LoRA published: '{trained_lora_id}' -> {train_job['meta']['lora_filename']}")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})

    # -- 1. Plain T2I -- no LoRA at all, identical to Generate's t2i ---------
    say("1) POST /subject/infer with NO lora_id -- a plain T2I render (== Generate's t2i)")
    plain = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "a lighthouse at dusk, oil painting"},
    )
    plain_job = poll(plain.json()["id"])
    assert plain_job["status"] == "complete", plain_job["error"]
    print(f"    meta: lora_id={plain_job['meta']['lora_id']!r} base={plain_job['meta']['base']!r} "
          f"resident models={manager.status()['loaded_models']}")
    save_result(plain_job, "1_plain_t2i.png")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})

    # -- 2. Generate the trained subject at low strength ----------------------
    say(f"2) POST /subject/infer with lora_id='{trained_lora_id}', strength=0.2 (LOW influence)")
    low = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": f"{trigger} hiking in the mountains",
              "lora_id": trained_lora_id, "strength": 0.2, "seed": 4242},
    )
    low_job = poll(low.json()["id"])
    assert low_job["status"] == "complete", low_job["error"]
    print(f"    meta: strength={low_job['meta']['strength']} trigger_word={low_job['meta']['trigger_word']!r} "
          f"resident models={manager.status()['loaded_models']} (no separate LoRA row)")
    save_result(low_job, "2_lora_strength_0.2.png")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})

    # -- 3. Same prompt/seed, HIGH strength -- the slider visibly changes -----
    say(f"3) Same prompt+seed, strength=1.4 (HIGH influence) -- the slider's plumbing-level proof")
    high = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": f"{trigger} hiking in the mountains",
              "lora_id": trained_lora_id, "strength": 1.4, "seed": 4242},
    )
    high_job = poll(high.json()["id"])
    assert high_job["status"] == "complete", high_job["error"]
    print(f"    meta: strength={high_job['meta']['strength']} (vs. {low_job['meta']['strength']} above)")
    save_result(high_job, "3_lora_strength_1.4.png")
    assert low_job["meta"]["strength"] != high_job["meta"]["strength"]
    print("    the two renders' injected strength_model values differ -- each PNG in "
          "scripts/_demo_out/subject_infer/ is labelled with its own injected params "
          "(open them side by side); the REAL perceptual difference is DV-112 (GPU only).")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})

    # -- 4. Upload an EXTERNAL LoRA ("any downloaded Flux LoRA") --------------
    say("4) POST /subject/lora/upload -- an EXTERNAL .safetensors, not trained in-app")
    with tempfile.TemporaryDirectory() as d:
        ext_path = Path(d) / "community_style.safetensors"
        write_minimal_safetensors(ext_path, "community_style", 16)
        ext_bytes = ext_path.read_bytes()
    uploaded = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("community_style.safetensors", ext_bytes, "application/octet-stream")},
        data={"label": "Community Style LoRA", "trigger_word": "cmtystyle"},
    ).json()
    print(f"    stored as '{uploaded['id']}' ({uploaded['size_bytes']} bytes, "
          f"trigger={uploaded['trigger_word']!r})")
    loras = client.get("/api/image_studio/subject/loras").json()["loras"]
    print(f"    the store now lists {len(loras)} LoRA(s): "
          f"{[item['id'] for item in loras]}")

    upload_infer = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "cmtystyle poster art", "lora_id": uploaded["id"], "strength": 0.9},
    )
    upload_job = poll(upload_infer.json()["id"])
    assert upload_job["status"] == "complete", upload_job["error"]
    save_result(upload_job, "4_uploaded_lora.png")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})

    # -- 5. Error paths: unknown lora_id (404), bad upload (422) --------------
    say("5) Error paths -- unknown lora_id (404) and an invalid upload (422)")
    missing = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "x", "lora_id": "does-not-exist"},
    )
    print(f"    unknown lora_id -> HTTP {missing.status_code}: {missing.json()['detail'][:80]}...")
    assert missing.status_code == 404

    bad_upload = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("not_a_lora.safetensors", b"definitely not a safetensors file", "application/octet-stream")},
    )
    print(f"    invalid upload content -> HTTP {bad_upload.status_code}: "
          f"{bad_upload.json()['detail'][:80]}...")
    assert bad_upload.status_code == 422

    say("Done. Renders (Pillow placeholders in mock mode) saved under "
        f"{OUT_DIR} -- open them to see each one labelled with its injected "
        "lora_name/strength_model. On the GPU machine the identical flow runs "
        "with OFFLINE_AI_EXECUTION_MODE=real (docs/FLUXGYM_SETUP.md §5; "
        "DV-111...DV-116).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
