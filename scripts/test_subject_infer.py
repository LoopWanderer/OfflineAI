"""Task 2.8 acceptance / manual test matrix: Image Studio **Custom Subject —
inference** (LoRA upload + generate on Flux fp8).

Run from the repo root. **One command per case** (several can be named at
once; they run in that order in one process, the fp8 base kept loaded):

    python scripts/test_subject_infer.py none        # no LoRA -- plain T2I (== Generate t2i)
    python scripts/test_subject_infer.py lora        # a store LoRA generates its subject
    python scripts/test_subject_infer.py strengths   # same prompt/seed at 3 strengths
    python scripts/test_subject_infer.py upload      # upload an external .safetensors, then infer
    python scripts/test_subject_infer.py 404         # an unknown lora_id is a clean 404
    python scripts/test_subject_infer.py switch      # VLM captioning, then an Infer render (DV-116)
    python scripts/test_subject_infer.py release     # an Infer render, then Release VRAM (DV-073)
    python scripts/test_subject_infer.py all         # none, lora, strengths, upload, 404

Options for real-hardware runs:

    --timeout S          seconds to wait for each job (default 1800, KI-090: a
                         cold fp8 load can pass the old fixed 900 s); also
                         raises the driver's per-prompt limit
                         (COMFY_EXECUTION_TIMEOUT_S) to match, in this process only
    --seed N             the sampler seed for every render (default: random;
                         `strengths` uses 12345 without it)
    --prompt TEXT        the prompt for every render (put the LoRA's trigger in
                         it); default: each case's built-in prompt
    --lora-id ID         use an EXISTING store LoRA for lora / strengths / switch
                         / release; without it they use the LoRA uploaded earlier
                         in the same run, else a synthetic seeded one
    --upload-file PATH   upload: a real LoRA .safetensors (default: a tiny
                         synthetic file); --trigger WORD / --label TEXT go with it
    --strengths W [W ...]  strengths: the values (default 0.2 0.8 1.4)
    --caption-image P [P ...]  switch: the photos to caption, at least 3
                         (default: three synthetic placeholders)
    --out DIR            save every render and its job meta there
    --verbose            print the backend's INFO log lines with timestamps
                         (model loads and unloads, the ComfyUI /free calls)

Each case drives the real `POST /api/image_studio/subject/infer` (and, for
`upload`, `POST /api/image_studio/subject/lora/upload`) endpoint so the Model
Manager service policy + `backend/comfy_driver.py` run for real, polls the
job to completion, and prints the result size, the resolved recipe
(with/without the LoRA node), the injected LoRA strength, the job time and the
**peak VRAM** estimate. Every render asserts the fp8 base (`image_primary`) is
the ONLY thing resident -- no separate Model-Manager row for the LoRA -- and
peak VRAM < 16GB.

The design doc (`01_PROJECT_DESIGN.md` §4.2b "Custom Subject -- inference"):
Flux.1-dev fp8 + a trained (Task 2.7) or uploaded `.safetensors` LoRA; a
small delta on Task 2.3's Generate T2I recipe.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every
image is a Pillow placeholder (labelled with the injected LoRA name/strength)
and the VRAM figures are ESTIMATES. On the GPU box set
`OFFLINE_AI_COMPONENT_MODES=comfy=real` (plus `vlm=real` for `switch`) and
look at the saved renders -- rows DV-111..DV-116 in
`docs/DEFERRED_VERIFICATION.md`, where the REAL trigger-token likeness,
strength-slider effect, and peak VRAM are checked against `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

# Allow `python scripts/test_subject_infer.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from scripts.mock_fluxgym import write_minimal_safetensors  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
PRIMARY_KEY = config.IMAGE_STUDIO_GEN_PRIMARY_KEY
DEFAULT_TIMEOUT_S = 1800.0
DEFAULT_STRENGTHS = [0.2, 0.8, 1.4]
CASES = ["none", "lora", "strengths", "upload", "404", "switch", "release"]
ALL_CASES = ["none", "lora", "strengths", "upload", "404"]


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def _decode(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


def _file_data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def raise_comfy_execution_timeout(config_module, timeout: float) -> float:
    """Let one ComfyUI prompt run as long as ``--timeout`` allows (KI-090, KI-103):
    raise ``COMFY_EXECUTION_TIMEOUT_S`` to ``timeout`` for this process, never
    lower it, and return the value in force (the same helper as test_generate.py)."""
    if timeout > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def show_vram(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB",
        flush=True,
    )
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def seed_store_lora(lora_id: str, *, trigger: str, label: str, kind: str = "person") -> None:
    """Write a store LoRA directly (mirrors a Task-2.7 published run) -- a
    real header-valid `.safetensors` (`scripts/mock_fluxgym`'s own writer) so
    real-mode header sniffing / ComfyUI file resolution has a genuine file
    to find, even though sandbox mode never inspects the bytes."""
    store = Path(config.IMAGE_STUDIO_LORAS_DIR)
    store.mkdir(parents=True, exist_ok=True)
    write_minimal_safetensors(store / f"{lora_id}.safetensors", lora_id, 16)
    (store / f"{lora_id}.json").write_text(
        json.dumps({"label": label, "trigger_word": trigger, "kind": kind}), encoding="utf-8"
    )


class Run:
    """What the cases share in one process: the options, and the LoRA an
    `upload` case published (later cases use it when --lora-id is absent)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.uploaded_id: Optional[str] = None

    def lora_id(self, fallback_id: str, fallback_trigger: str, fallback_label: str) -> str:
        if self.args.lora_id:
            return self.args.lora_id
        if self.uploaded_id:
            return self.uploaded_id
        seed_store_lora(fallback_id, trigger=fallback_trigger, label=fallback_label)
        return fallback_id

    def prompt(self, default: str) -> str:
        return self.args.prompt or default

    def seed_payload(self, default: Optional[int] = None) -> dict:
        seed = self.args.seed if self.args.seed is not None else default
        return {} if seed is None else {"seed": seed}

    def save(self, label: str, final: dict) -> None:
        out = self.args.out
        if out is None:
            return
        out.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^a-z0-9.]+", "_", label.lower()).strip("_")
        for i, img in enumerate(final["images"]):
            suffix = "" if i == 0 else f"_{i}"
            (out / f"{stem}{suffix}.png").write_bytes(_decode(img["data_url"]))
        (out / f"{stem}_meta.json").write_text(
            json.dumps({"status": final["status"], "meta": final["meta"]}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"  saved {stem}.png (+ meta) to {out}", flush=True)


def run_infer_case(client, run: Run, label: str, payload: dict, *, expect_lora: bool) -> dict:
    rule(f"SUBJECT INFER :: {label}")
    print(f"  POST /api/image_studio/subject/infer  "
          f"(lora_id={payload.get('lora_id')!r}, strength={payload.get('strength')}, "
          f"seed={payload.get('seed', 'random')}, prompt={payload.get('prompt')!r})", flush=True)
    started = time.time()
    response = client.post("/api/image_studio/subject/infer", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started {started:.0f}; VRAM after acquire:", flush=True)
    show_vram(client)

    timeout = run.args.timeout
    if not jobs.join(job_id, timeout=timeout):
        raise SystemExit(f"FAIL {label}: job did not finish within {timeout:.0f}s (raise --timeout)")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    from PIL import Image

    img = final["images"][0]
    with Image.open(io.BytesIO(_decode(img["data_url"]))) as decoded:
        size = decoded.size
        fmt = decoded.format
    print(f"  -> {len(final['images'])} image(s); first {fmt} {size}; "
          f"job {time.time() - started:.0f}s (end {time.time():.0f})", flush=True)
    print(f"     lora_id={meta.get('lora_id')!r} trigger_word={meta.get('trigger_word')!r} "
          f"strength={meta.get('strength')!r} base={meta.get('base')!r} seed={meta.get('seed')!r}")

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
    run.save(label, final)
    print(f"  OK {label}: fp8 base{' + LoRA' if expect_lora else ' (plain T2I)'}, <16GB", flush=True)
    return final


def run_none_case(client, run: Run) -> None:
    run_infer_case(
        client, run, "none (no LoRA -- plain T2I)",
        {"prompt": run.prompt("a lighthouse at dusk, oil painting"), **run.seed_payload()},
        expect_lora=False,
    )


def run_lora_case(client, run: Run) -> None:
    lora_id = run.lora_id("demo-marco-ab12", "mrc0person", "Demo Marco")
    run_infer_case(
        client, run, f"lora ({lora_id})",
        {"prompt": run.prompt("mrc0person hiking in the mountains"), "lora_id": lora_id,
         "strength": 0.8, **run.seed_payload()},
        expect_lora=True,
    )


def run_strengths_case(client, run: Run) -> None:
    lora_id = run.lora_id("demo-strength-ab12", "mrc0person", "Demo Strength")
    strengths = list(run.args.strengths)
    rule(f"SUBJECT INFER :: strengths {strengths} (same prompt/seed, LoRA={lora_id})")
    seen = []
    for strength in strengths:
        final = run_infer_case(
            client, run, f"strength={strength} ({lora_id})",
            {"prompt": run.prompt("mrc0person portrait, studio light"), "lora_id": lora_id,
             "strength": strength, **run.seed_payload(12345)},
            expect_lora=True,
        )
        seen.append(final["meta"]["strength"])
    if seen != strengths:
        raise SystemExit(f"FAIL strengths: expected {strengths}, job metas reported {seen}")
    print(f"  OK strengths: {strengths} all reached the job meta distinctly "
          f"(the plumbing-level proof the slider changes influence; the "
          f"PERCEPTUAL difference in the render is DV-112, real hardware only)")


def run_upload_case(client, run: Run) -> None:
    rule("SUBJECT INFER :: upload (external .safetensors -> the shared store -> infer)")
    args = run.args
    if args.upload_file is not None:
        filename = args.upload_file.name
        data = args.upload_file.read_bytes()
        trigger = args.trigger or ""
        label = args.label or args.upload_file.stem
        prompt = run.prompt(f"{trigger} at the beach".strip())
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "uploaded_subject.safetensors"
            write_minimal_safetensors(path, "uploaded_subject", 16)
            data = path.read_bytes()
        filename, trigger, label = "uploaded_subject.safetensors", "up1oadsubj", "Uploaded Demo Subject"
        prompt = run.prompt("up1oadsubj at the beach")
    print(f"  POST /api/image_studio/subject/lora/upload  ({filename}, {len(data)} bytes, "
          f"trigger={trigger!r})", flush=True)
    started = time.time()
    upload = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": (filename, data, "application/octet-stream")},
        data={"label": label, "trigger_word": trigger},
    )
    if upload.status_code != 200:
        raise SystemExit(f"FAIL upload: HTTP {upload.status_code} {upload.text[:300]}")
    entry = upload.json()
    print(f"  -> stored as '{entry['id']}' ({entry['size_bytes']} bytes, "
          f"trigger={entry['trigger_word']!r}) in {time.time() - started:.1f}s", flush=True)
    listed = client.get("/api/image_studio/subject/loras").json()["loras"]
    if not any(item["id"] == entry["id"] for item in listed):
        raise SystemExit("FAIL upload: the uploaded LoRA is not listed in GET /subject/loras")
    run.uploaded_id = entry["id"]
    run_infer_case(
        client, run, f"generate with the uploaded LoRA ({entry['id']})",
        {"prompt": prompt, "lora_id": entry["id"], "strength": 1.0, **run.seed_payload()},
        expect_lora=True,
    )
    print("  OK upload: external .safetensors validated, published, listed, and used to generate")


def run_404_case(client, run: Run) -> None:
    rule("SUBJECT INFER :: 404 (unknown lora_id)")
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "x", "lora_id": "definitely-does-not-exist"},
    )
    print(f"  -> HTTP {response.status_code}: {response.json().get('detail', '')[:96]}")
    if response.status_code != 404:
        raise SystemExit(f"FAIL 404: expected HTTP 404, got {response.status_code}")
    print("  OK 404: an unknown lora_id is refused cleanly before any model load")


def _caption_images(run: Run) -> List[str]:
    if run.args.caption_image:
        return [_file_data_url(p) for p in run.args.caption_image]
    from PIL import Image

    urls = []
    for colour in ("#c06040", "#4060c0", "#40a060"):  # the caption endpoint wants >= 3
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), colour).save(buffer, format="PNG")
        urls.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
    return urls


def run_switch_case(client, run: Run) -> None:
    """DV-116: caption a few photos (loads the VLM), then an Infer render (the
    fp8 base): the VLM must be unloaded before the fp8 base loads."""
    rule("SUBJECT INFER :: switch (VLM captioning -> Infer render)")
    images = _caption_images(run)
    started = time.time()
    response = client.post("/api/image_studio/subject/caption",
                           json={"kind": "person", "name": "switchtest", "images": images})
    if response.status_code != 200:
        raise SystemExit(f"FAIL switch: caption HTTP {response.status_code} {response.text[:300]}")
    job_id = response.json()["id"]
    if not jobs.join(job_id, timeout=run.args.timeout):
        raise SystemExit(f"FAIL switch: captioning did not finish within {run.args.timeout:.0f}s")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL switch: caption status={final['status']} error={final.get('error')}")
    captions = final["meta"].get("captions") or []
    print(f"  captioned {len(captions)} image(s) in {time.time() - started:.0f}s "
          f"(end {time.time():.0f}); trigger={final['meta'].get('trigger_word')!r}", flush=True)
    for c in captions:
        print(f"    caption: {c!r}", flush=True)
    print("  VRAM after captioning (the VLM should be the resident model):", flush=True)
    _, loaded = show_vram(client)
    if run.args.out is not None:
        run.args.out.mkdir(parents=True, exist_ok=True)
        (run.args.out / "switch_captions.json").write_text(
            json.dumps({"loaded_after_caption": loaded, "meta": final["meta"]}, indent=2,
                       default=str), encoding="utf-8")
    lora_id = run.args.lora_id or run.uploaded_id
    payload = {"prompt": run.prompt("a lighthouse at dusk, oil painting"), **run.seed_payload()}
    if lora_id:
        payload.update(lora_id=lora_id, strength=0.8)
    run_infer_case(client, run, "switch: infer after captioning", payload, expect_lora=bool(lora_id))
    print("  OK switch: the render ran with only the fp8 base resident (read the log for the "
          "VLM unload before the fp8 load)")


def run_release_case(client, run: Run) -> None:
    """DV-073: an Infer render loads the fp8 base, then Release VRAM
    (`POST /api/vram/release` -> ComfyUI /free) must drop the card toward
    baseline while ComfyUI stays up."""
    rule("SUBJECT INFER :: release (render, then Release VRAM)")
    lora_id = run.args.lora_id or run.uploaded_id
    payload = {"prompt": run.prompt("a lighthouse at dusk, oil painting"), **run.seed_payload()}
    if lora_id:
        payload.update(lora_id=lora_id, strength=0.8)
    run_infer_case(client, run, "release: render", payload, expect_lora=bool(lora_id))
    time.sleep(5)  # a few sampler ticks at the loaded level
    t0 = time.time()
    print(f"  POST /api/vram/release at {t0:.0f}", flush=True)
    response = client.post("/api/vram/release")
    print(f"  -> HTTP {response.status_code} {response.text[:200]} in {time.time() - t0:.1f}s",
          flush=True)
    show_vram(client)
    from backend import comfy_driver

    alive = False
    try:
        alive = bool(comfy_driver.get_client().system_stats())
    except Exception as exc:  # noqa: BLE001
        print(f"  ComfyUI liveness check failed: {exc}", flush=True)
    print(f"  ComfyUI still answering after the release: {alive}", flush=True)
    time.sleep(10)  # let the sampler record the dropped level
    print(f"  release window end {time.time():.0f}", flush=True)


RUNNERS = {
    "none": run_none_case, "lora": run_lora_case, "strengths": run_strengths_case,
    "upload": run_upload_case, "404": run_404_case, "switch": run_switch_case,
    "release": run_release_case,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", nargs="+", choices=[*CASES, "all"], help="which case(s) to run")
    parser.add_argument("--lora-id", default=None,
                        help="use an EXISTING store LoRA (e.g. a real Task-2.7 training "
                        "run's output) for lora / strengths / switch / release")
    parser.add_argument("--upload-file", type=Path, default=None, metavar="PATH",
                        help="upload: a real LoRA .safetensors")
    parser.add_argument("--trigger", default=None, help="upload: the LoRA's trigger word")
    parser.add_argument("--label", default=None, help="upload: the LoRA's label")
    parser.add_argument("--prompt", default=None, help="the prompt for every render")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--strengths", type=float, nargs="+", default=list(DEFAULT_STRENGTHS),
                        metavar="W")
    parser.add_argument("--caption-image", type=Path, nargs="+", default=None, metavar="P")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    parser.add_argument("--verbose", action="store_true",
                        help="print the backend's INFO log lines with timestamps")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    saved_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    exec_timeout = raise_comfy_execution_timeout(config, args.timeout)

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"component_mode('vlm')={config.component_mode('vlm')}, "
          f"timeout={args.timeout:.0f}s (per ComfyUI prompt {exec_timeout:.0f}s), "
          f"seed={args.seed if args.seed is not None else 'random'}, "
          f"loras store={config.IMAGE_STUDIO_LORAS_DIR}", flush=True)

    wanted: List[str] = []
    for name in args.case:
        for case in (ALL_CASES if name == "all" else [name]):
            if case not in wanted:
                wanted.append(case)
    run = Run(args)
    try:
        with TestClient(app) as client:
            client.post("/api/products/image_studio/activate")
            for case in wanted:
                RUNNERS[case](client, run)
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S = saved_timeout
        manager.release_all()

    print("\nOK: custom-subject inference matrix complete. In mock mode the images "
          "are Pillow placeholders and the VRAM figures are ESTIMATES; on the GPU "
          "box run with comfy=real for the real LoRA-conditioned renders + real "
          "VRAM (DV-111..DV-116).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
