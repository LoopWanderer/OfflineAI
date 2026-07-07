"""Task 2.8 acceptance / manual test matrix: Image Studio **Custom Subject —
inference** (LoRA upload + generate on Flux fp8).

Run from the repo root. **One command per case**:

    python scripts/test_subject_infer.py none        # no LoRA -- plain T2I (== Generate t2i)
    python scripts/test_subject_infer.py lora        # a store LoRA generates its subject
    python scripts/test_subject_infer.py strengths   # same prompt/seed at 3 strengths
    python scripts/test_subject_infer.py upload      # upload an external .safetensors, then infer
    python scripts/test_subject_infer.py 404         # an unknown lora_id is a clean 404
    python scripts/test_subject_infer.py all         # the whole matrix

Each case drives the real `POST /api/image_studio/subject/infer` (and, for
`upload`, `POST /api/image_studio/subject/lora/upload`) endpoint so the Model
Manager service policy + `backend/comfy_driver.py` run for real, polls the
job to completion, and prints the result size, the resolved recipe
(with/without the LoRA node), the injected LoRA strength, and the **peak
VRAM** estimate. Every render asserts the fp8 base (`image_primary`) is the
ONLY thing resident -- no separate Model-Manager row for the LoRA -- and
peak VRAM < 16GB.

The design doc (`01_PROJECT_DESIGN.md` §4.2b "Custom Subject -- inference"):
Flux.1-dev fp8 + a trained (Task 2.7) or uploaded `.safetensors` LoRA; a
small delta on Task 2.3's Generate T2I recipe.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every
image is a Pillow placeholder (labelled with the injected LoRA name/strength)
and the VRAM figures are ESTIMATES. On the dev GPU box set
`OFFLINE_AI_EXECUTION_MODE=real` (and flip `COMPONENT_MODE["comfy"]`) and
paste the output back -- rows DV-111..DV-116 in
`docs/DEFERRED_VERIFICATION.md`, where the REAL trigger-token likeness,
strength-slider effect, and peak VRAM are checked against `nvidia-smi`. Pass
`--lora-id <id>` to use an existing store LoRA (e.g. a real Task-2.7 training
run's output) instead of seeding a synthetic one.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

# Allow `python scripts/test_subject_infer.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from scripts.mock_fluxgym import write_minimal_safetensors  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
PRIMARY_KEY = config.IMAGE_STUDIO_GEN_PRIMARY_KEY


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def show_vram(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB"
    )
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def seed_store_lora(lora_id: str, *, trigger: str, label: str, kind: str = "person") -> None:
    """Write a store LoRA directly (mirrors a Task-2.7 published run) -- a
    real header-valid `.safetensors` (`scripts/mock_fluxgym`'s own writer) so
    real-mode header sniffing / ComfyUI file resolution has a genuine file
    to find, even though sandbox mode never inspects the bytes."""
    import json

    store = Path(config.IMAGE_STUDIO_LORAS_DIR)
    store.mkdir(parents=True, exist_ok=True)
    write_minimal_safetensors(store / f"{lora_id}.safetensors", lora_id, 16)
    (store / f"{lora_id}.json").write_text(
        json.dumps({"label": label, "trigger_word": trigger, "kind": kind}), encoding="utf-8"
    )


def run_infer_case(client, label: str, payload: dict, *, expect_lora: bool) -> dict:
    rule(f"SUBJECT INFER :: {label}")
    print(f"  POST /api/image_studio/subject/infer  "
          f"(lora_id={payload.get('lora_id')!r}, strength={payload.get('strength')})")
    response = client.post("/api/image_studio/subject/infer", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; VRAM after acquire:")
    show_vram(client)

    if not jobs.join(job_id, timeout=900.0):
        raise SystemExit(f"FAIL {label}: job did not finish in time")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    from PIL import Image

    img = final["images"][0]
    data = base64.b64decode(img["data_url"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as decoded:
        size = decoded.size
        fmt = decoded.format
    print(f"  -> {len(final['images'])} image(s); first {fmt} {size}")
    print(f"     lora_id={meta.get('lora_id')!r} trigger_word={meta.get('trigger_word')!r} "
          f"strength={meta.get('strength')!r} base={meta.get('base')!r}")

    est = float(meta.get("est_vram_gb", 0.0))
    mm_peak, loaded = show_vram(client)
    print(f"  PEAK VRAM (estimate) {est:.2f}GB  {'OK <16GB' if est < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if est >= VRAM_LIMIT_GB or mm_peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM (est {est:.2f} / MM {mm_peak:.2f}) >= {VRAM_LIMIT_GB}GB")
    if loaded != [PRIMARY_KEY]:
        raise SystemExit(
            f"FAIL {label}: expected ONLY the fp8 base '{PRIMARY_KEY}' resident "
            f"(no separate LoRA row), got {loaded}"
        )
    if expect_lora and not meta.get("lora_id"):
        raise SystemExit(f"FAIL {label}: expected a LoRA to be attached, meta shows none")
    if not expect_lora and meta.get("lora_id") is not None:
        raise SystemExit(f"FAIL {label}: expected NO LoRA, meta shows {meta.get('lora_id')!r}")
    print(f"  OK {label}: fp8 base{' + LoRA' if expect_lora else ' (plain T2I)'}, <16GB")
    return final


def run_none_case(client) -> None:
    run_infer_case(
        client, "none (no LoRA -- plain T2I)",
        {"prompt": "a lighthouse at dusk, oil painting"},
        expect_lora=False,
    )


def run_lora_case(client, lora_id: "str | None") -> None:
    if lora_id is None:
        lora_id = "demo-marco-ab12"
        seed_store_lora(lora_id, trigger="mrc0person", label="Demo Marco")
    run_infer_case(
        client, f"lora ({lora_id})",
        {"prompt": "mrc0person hiking in the mountains", "lora_id": lora_id, "strength": 0.8},
        expect_lora=True,
    )


def run_strengths_case(client, lora_id: "str | None") -> None:
    if lora_id is None:
        lora_id = "demo-strength-ab12"
        seed_store_lora(lora_id, trigger="mrc0person", label="Demo Strength")
    rule(f"SUBJECT INFER :: strengths (same prompt/seed, LoRA={lora_id})")
    strengths = [0.2, 0.8, 1.4]
    seen = []
    for strength in strengths:
        final = run_infer_case(
            client, f"strength={strength}",
            {"prompt": "mrc0person portrait, studio light", "lora_id": lora_id,
             "strength": strength, "seed": 12345},
            expect_lora=True,
        )
        seen.append(final["meta"]["strength"])
        client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    if seen != strengths:
        raise SystemExit(f"FAIL strengths: expected {strengths}, job metas reported {seen}")
    print(f"  OK strengths: {strengths} all reached the job meta distinctly "
          f"(the plumbing-level proof the slider changes influence; the "
          f"PERCEPTUAL difference in the render is DV-112, real hardware only)")


def run_upload_case(client) -> None:
    rule("SUBJECT INFER :: upload (external .safetensors -> the shared store -> infer)")
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "uploaded_subject.safetensors"
        write_minimal_safetensors(path, "uploaded_subject", 16)
        data = path.read_bytes()

    print(f"  POST /api/image_studio/subject/lora/upload  ({len(data)} bytes)")
    upload = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("uploaded_subject.safetensors", data, "application/octet-stream")},
        data={"label": "Uploaded Demo Subject", "trigger_word": "up1oadsubj"},
    )
    if upload.status_code != 200:
        raise SystemExit(f"FAIL upload: HTTP {upload.status_code} {upload.text}")
    entry = upload.json()
    print(f"  -> stored as '{entry['id']}' ({entry['size_bytes']} bytes, "
          f"trigger={entry['trigger_word']!r})")

    listed = client.get("/api/image_studio/subject/loras").json()["loras"]
    if not any(item["id"] == entry["id"] for item in listed):
        raise SystemExit("FAIL upload: the uploaded LoRA is not listed in GET /subject/loras")

    run_infer_case(
        client, f"generate with the uploaded LoRA ({entry['id']})",
        {"prompt": "up1oadsubj at the beach", "lora_id": entry["id"], "strength": 1.0},
        expect_lora=True,
    )
    print("  OK upload: external .safetensors validated, published, listed, and used to generate")


def run_404_case(client) -> None:
    rule("SUBJECT INFER :: 404 (unknown lora_id)")
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "x", "lora_id": "definitely-does-not-exist"},
    )
    print(f"  -> HTTP {response.status_code}: {response.json().get('detail', '')[:96]}")
    if response.status_code != 404:
        raise SystemExit(f"FAIL 404: expected HTTP 404, got {response.status_code}")
    print("  OK 404: an unknown lora_id is refused cleanly before any model load")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "case", choices=["none", "lora", "strengths", "upload", "404", "all"],
        help="which case to run",
    )
    parser.add_argument(
        "--lora-id", default=None,
        help="use an EXISTING store LoRA (e.g. a real Task-2.7 training run's "
        "output) instead of seeding a synthetic one for 'lora'/'strengths'",
    )
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    args = parser.parse_args()

    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"loras store={config.IMAGE_STUDIO_LORAS_DIR}")

    order = ["none", "lora", "strengths", "upload", "404"]
    wanted = order if args.case == "all" else [args.case]

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        for case in wanted:
            if case == "none":
                run_none_case(client)
            elif case == "lora":
                run_lora_case(client, args.lora_id)
            elif case == "strengths":
                run_strengths_case(client, args.lora_id)
            elif case == "upload":
                run_upload_case(client)
            elif case == "404":
                run_404_case(client)
            # Leave the product between cases so each peak is from a clean baseline.
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})

    manager.release_all()
    print("\nOK: Custom-Subject-inference matrix complete. In mock mode the images "
          "are Pillow placeholders and the VRAM figures are ESTIMATES; run with "
          "OFFLINE_AI_EXECUTION_MODE=real on the GPU box for a real LoRA-conditioned "
          "render, the real strength-slider effect, and real VRAM (DV-111..DV-116).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
