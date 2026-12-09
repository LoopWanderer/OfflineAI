"""Task 2.3 acceptance / manual test matrix: Image Studio **Generate**.

Run from the repo root. **One command per sub-mode** (this IS the manual test
matrix to run on the GPU machine in Phase 8):

    python scripts/test_generate.py t2i                     # text-to-image
    python scripts/test_generate.py i2i                     # image-to-image
    python scripts/test_generate.py reference               # IP-Adapter only
    python scripts/test_generate.py reference --control depth   # + ControlNet depth
    python scripts/test_generate.py reference --control canny   # + ControlNet canny
    python scripts/test_generate.py reference --control pose    # + ControlNet pose
    python scripts/test_generate.py reference-all           # depth, canny, pose in turn
    python scripts/test_generate.py oom-fallback           # force fp8 -> Q5_K_S
    python scripts/test_generate.py all                    # the whole matrix

Options for real-hardware runs:

    --timeout S          seconds to wait for each job (default 1800: loading a new
                         model combination from slow storage takes 5-7 min); also
                         raises the driver's per-prompt limit
                         (COMFY_EXECUTION_TIMEOUT_S, default 1800 s) to match
                         when it is longer, in this process only
    --seed N             the same sampler seed for every job (default: random)
    --size WxH           output size, e.g. 2048x2048 (default: 1024x1024, and
                         1536x1536 for oom-fallback); the service clamps each
                         edge to 256..2048
    --prompt TEXT        replace the sub-mode's built-in prompt
    --image P [P ...]    real input/reference photo(s); with several, the sub-mode
                         runs once per photo
    --ip-weight W [W ...]  reference / oom-fallback: IP-Adapter strength(s); with
                         several, the sub-mode runs once per value
    --ip-adapter FILE    reference / oom-fallback: the IP-Adapter checkpoint to
                         load, e.g. flux-ip-adapter-v2.safetensors (default:
                         config.IMAGE_STUDIO_GEN_IP_ADAPTER)
    --out DIR            save every result image there
    --verbose            print the backend's INFO log lines with timestamps
                         (model loads, /free calls, the downgrade)

Runs of one sub-mode (every photo x every strength) go back to back with the
models kept loaded, so a strength sweep costs one model load. The strength is
applied by setting `config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT` in this process
before each request (the service reads it per request), which is what
`OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT` sets at import.

Each sub-mode drives the real `POST /api/image_studio/generate` endpoint (so
the Model Manager service policy + `backend/comfy_driver.py` run for real),
polls the job to completion, and prints the result size, the base format used
(fp8 / Q5_K_S), the job time, and the **peak VRAM** (the Model Manager
estimate; on the GPU box cross-check `nvidia-smi` / the dashboard bar). Every
run asserts peak VRAM < 16GB and releases VRAM at the end.

`oom-fallback` raises the resolution above the fp8 edge to force the documented
fp8 -> Q5_K_S downgrade (design doc §4.3): in the sandbox the mock ComfyUI
raises a typed `ComfyOutOfMemoryError`; on real hardware the run must bust the
card's VRAM for real (ComfyUI 0.47 streams weights by default, so see
`docs/BRINGUP_LOG.md` for how DV-079 was forced). Either way the driver retries
once on the GGUF Q5_K_S variant and the final image is produced from the
lighter recipe. The script prints whether the fallback fired.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder labelled with the injected params, and VRAM is the Model
Manager estimate. On the dev GPU machine set `OFFLINE_AI_EXECUTION_MODE=real`
(and/or flip `COMPONENT_MODE["comfy"]`) and paste the output back -- rows
DV-077..DV-081 in `docs/DEFERRED_VERIFICATION.md`.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# Allow `python scripts/test_generate.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
# Long enough for a cold load of a new model combination from the RunPod
# network volume (5-7 min) plus sampling at the largest size (KI-090).
DEFAULT_TIMEOUT_S = 1800.0


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def parse_size(text: str) -> Tuple[int, int]:
    """`--size` value: 'WxH' (e.g. '2048x2048') -> (2048, 2048)."""
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", text)
    if not match or int(match.group(1)) <= 0 or int(match.group(2)) <= 0:
        raise argparse.ArgumentTypeError(f"expected WxH such as 2048x2048, got {text!r}")
    return int(match.group(1)), int(match.group(2))


def sample_image_data_url(image_path: Optional[Path], colour: str = "steelblue") -> str:
    """A real photo if `--image` was given, else a synthetic 512x512 sample so
    the i2i / reference sub-modes are self-contained in the sandbox."""
    from PIL import Image, ImageDraw

    if image_path is not None:
        data = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    image = Image.new("RGB", (512, 512), colour)
    draw = ImageDraw.Draw(image)
    draw.ellipse([128, 128, 384, 384], fill="orange", outline="white", width=6)
    draw.rectangle([40, 40, 472, 472], outline="white", width=4)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def peak_vram(client) -> float:
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB"
    )
    return float(status["estimated_vram_gb"])


SUBMODES = {
    "t2i": lambda img: {"mode": "t2i", "prompt": "a red fox in a snowy forest, cinematic"},
    "i2i": lambda img: {"mode": "i2i", "prompt": "turn it into an oil painting",
                         "images": [img], "denoise": 0.6},
    "reference": lambda img: {"mode": "reference", "prompt": "the same subject on a beach",
                              "images": [img]},
    "oom-fallback": lambda img: {"mode": "reference", "prompt": "a portrait in this style",
                                 "images": [img], "width": 1536, "height": 1536,
                                 "control": "depth"},
}
# The sub-modes whose request goes through the IP-Adapter (`--ip-weight` applies).
_REFERENCE_SUBMODES = {"reference", "oom-fallback"}
_CONTROL_CYCLE = ("depth", "canny", "pose")


@dataclass
class Run:
    """One generate request of the plan."""

    submode: str                 # a SUBMODES key
    payload: dict
    image_name: str              # photo stem, or "sample" for the synthetic one
    ip_weight: Optional[float]   # None: leave config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT as is

    @property
    def control(self) -> str:
        return self.payload.get("control") or "none"

    @property
    def label(self) -> str:
        parts = [self.submode]
        if self.control != "none":
            parts.append(f"control={self.control}")
        if self.payload.get("images"):
            parts.append(f"image={self.image_name}")
        if self.ip_weight is not None:
            parts.append(f"ip={self.ip_weight:g}")
        return " ".join(parts)


def build_plan(
    submode: str,
    images: Sequence[Tuple[str, str]],
    *,
    control: Optional[str] = None,
    seed: Optional[int] = None,
    size: Optional[Tuple[int, int]] = None,
    prompt: Optional[str] = None,
    ip_weights: Optional[Sequence[float]] = None,
) -> List[List[Run]]:
    """The requests to send, grouped: the runs of one group share a model
    combination and go back to back; the caller unloads between groups so each
    group's VRAM peak starts from a clean baseline. `images` is a list of
    `(name, data_url)`; t2i ignores it. Raises ValueError when `ip_weights` is
    given but no sub-mode in the plan uses the IP-Adapter."""
    if submode == "all":
        names = ["t2i", "i2i", "reference", "oom-fallback"]
    elif submode == "reference-all":
        names = ["reference"] * len(_CONTROL_CYCLE)
    else:
        names = [submode]
    if ip_weights and not _REFERENCE_SUBMODES.intersection(names):
        raise ValueError("--ip-weight applies only to reference and oom-fallback")
    if not images:
        raise ValueError("build_plan needs at least one image (the synthetic sample)")

    groups: List[List[Run]] = []
    for i, name in enumerate(names):
        group_control = None
        if name == "reference":
            group_control = _CONTROL_CYCLE[i] if submode == "reference-all" else control
        group_images = images[:1] if name == "t2i" else images
        weights: Sequence[Optional[float]] = (
            list(ip_weights) if ip_weights and name in _REFERENCE_SUBMODES else [None]
        )
        group: List[Run] = []
        for image_name, data_url in group_images:
            for weight in weights:
                payload = SUBMODES[name](data_url)
                if group_control:
                    payload["control"] = group_control
                if seed is not None:
                    payload["seed"] = seed
                if size is not None:
                    payload["width"], payload["height"] = size
                if prompt:
                    payload["prompt"] = prompt
                group.append(Run(name, payload, image_name, weight))
        groups.append(group)
    return groups


def result_filename(seq: int, run: Run, seed: Optional[int]) -> str:
    """A self-describing file name for a saved result."""
    parts = [f"{seq:02d}", run.submode]
    if run.control != "none":
        parts.append(run.control)
    if run.payload.get("images"):
        parts.append(re.sub(r"[^A-Za-z0-9.-]+", "-", run.image_name))
    if run.ip_weight is not None:
        parts.append(f"ip{run.ip_weight:g}")
    if seed is not None:
        parts.append(f"s{seed}")
    return "_".join(parts) + ".png"


def raise_comfy_execution_timeout(config_module, timeout: float) -> float:
    """Let one ComfyUI prompt run as long as ``--timeout`` allows (KI-090, KI-103).

    Besides the job wait, the driver stops any single ComfyUI prompt after
    ``config.COMFY_EXECUTION_TIMEOUT_S`` (1800 s by default; it was 600 s when a
    cold 2048x2048 reference job was cut off at step 21/25), read when the
    ComfyUI client is first built. Raise it to ``--timeout`` for this process
    only (never lower it) and return the value in force.
    """
    if timeout > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def run_submode(client, label: str, payload: dict, *, timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    rule(f"GENERATE :: {label}")
    print(f"  POST /api/image_studio/generate  {{mode={payload.get('mode', 't2i')}, "
          f"size={payload.get('width', 1024)}x{payload.get('height', 1024)}, "
          f"control={payload.get('control', 'none')}, seed={payload.get('seed', 'random')}}}")
    started = time.monotonic()
    response = client.post("/api/image_studio/generate", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; peak VRAM after fp8 acquire:")
    peak = peak_vram(client)

    if not jobs.join(job_id, timeout=timeout):
        raise SystemExit(f"FAIL {label}: job did not finish within {timeout:.0f}s "
                         f"(raise --timeout)")
    elapsed = time.monotonic() - started
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    img = final["images"][0]
    data = base64.b64decode(img["data_url"].split(",", 1)[1])
    from PIL import Image

    with Image.open(io.BytesIO(data)) as decoded:
        size = decoded.size
    print(f"  -> {len(final['images'])} image(s); first {decoded.format} {size}; job {elapsed:.0f}s")
    print(f"     base={meta.get('base')} variant={meta.get('variant')} "
          f"downgraded={meta.get('downgraded', False)} seed={meta.get('seed')}")
    peak = max(peak, peak_vram(client))
    print(f"  PEAK VRAM (estimate) {peak:.2f}GB  {'OK <16GB' if peak < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM {peak:.2f}GB exceeds {VRAM_LIMIT_GB}GB")
    return final


def fallback_verdict(meta: dict) -> str:
    """One line saying whether the fp8 -> Q5_K_S fallback fired (DV-079)."""
    if meta.get("variant") == "fallback" and meta.get("base") == "Q5_K_S":
        return "FALLBACK FIRED: fp8 ran out of memory, the image came from the Q5_K_S recipe"
    return ("FALLBACK DID NOT FIRE: fp8 finished without running out of memory, "
            "so DV-079 is not exercised")


def save_result(out_dir: Path, seq: int, run: Run, final: dict) -> Path:
    img = final["images"][0]
    path = out_dir / result_filename(seq, run, final["meta"].get("seed"))
    path.write_bytes(base64.b64decode(img["data_url"].split(",", 1)[1]))
    print(f"  saved {path}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("submode", choices=[*SUBMODES, "reference-all", "all"],
                        help="which Generate sub-mode to run")
    parser.add_argument("--control", choices=["none", "depth", "canny", "pose"],
                        default=None, help="reference: ControlNet structure mode")
    parser.add_argument("--image", type=Path, nargs="+", default=None, metavar="PATH",
                        help="real input/reference photo(s) instead of the synthetic sample; "
                             "the sub-mode runs once per photo")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                        help=f"seconds to wait for each job (default {DEFAULT_TIMEOUT_S:.0f})")
    parser.add_argument("--seed", type=int, default=None,
                        help="sampler seed for every job (default: random per job)")
    parser.add_argument("--size", type=parse_size, default=None, metavar="WxH",
                        help="output size, overriding the sub-mode's default")
    parser.add_argument("--prompt", default=None, help="replace the sub-mode's prompt")
    parser.add_argument("--ip-weight", type=float, nargs="+", default=None, metavar="W",
                        help="reference/oom-fallback: IP-Adapter strength(s), one run per value")
    parser.add_argument("--ip-adapter", default=None, metavar="FILE",
                        help="reference/oom-fallback: IP-Adapter checkpoint to load "
                             "(default: config.IMAGE_STUDIO_GEN_IP_ADAPTER)")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="save every result image in this folder")
    parser.add_argument("--verbose", action="store_true",
                        help="print the backend's INFO log lines with timestamps")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.image:
        images = [(p.stem, sample_image_data_url(p)) for p in args.image]
    else:
        images = [("sample", sample_image_data_url(None))]
    try:
        plan = build_plan(args.submode, images, control=args.control, seed=args.seed,
                          size=args.size, prompt=args.prompt, ip_weights=args.ip_weight)
    except ValueError as exc:
        parser.error(str(exc))
    if args.ip_adapter is not None and not any(
            run.submode in _REFERENCE_SUBMODES for group in plan for run in group):
        parser.error("--ip-adapter applies only to reference and oom-fallback")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    if args.verbose:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from backend import config
    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    # No real GPU in the sandbox -> Model Manager estimate drives the meter.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    default_ip_weight = config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT
    default_ip_adapter = config.IMAGE_STUDIO_GEN_IP_ADAPTER
    if args.ip_adapter is not None:
        config.IMAGE_STUDIO_GEN_IP_ADAPTER = args.ip_adapter
    default_exec_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    exec_timeout = raise_comfy_execution_timeout(config, args.timeout)
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"fp8 OOM edge={config.IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX}px (mock only), "
          f"default IP weight={default_ip_weight:g}, "
          f"IP-Adapter={config.IMAGE_STUDIO_GEN_IP_ADAPTER}, timeout={args.timeout:.0f}s "
          f"(per ComfyUI prompt {exec_timeout:.0f}s)")

    seq = 0
    try:
        with TestClient(app) as client:
            client.post("/api/products/image_studio/activate")
            for group in plan:
                for run in group:
                    if run.ip_weight is not None:
                        config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT = run.ip_weight
                    if run.submode in _REFERENCE_SUBMODES:
                        print(f"\n  IP-Adapter strength {config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT:g}")
                    final = run_submode(client, run.label, run.payload, timeout=args.timeout)
                    seq += 1
                    if args.out is not None:
                        save_result(args.out, seq, run, final)
                    if run.submode == "oom-fallback":
                        print(f"  {fallback_verdict(final['meta'])}")
                # Leaving the product between groups frees VRAM (service policy)
                # so each group's peak is measured from a clean baseline.
                client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT = default_ip_weight
        config.IMAGE_STUDIO_GEN_IP_ADAPTER = default_ip_adapter
        config.COMFY_EXECUTION_TIMEOUT_S = default_exec_timeout

    manager.release_all()
    print(f"\nOK: Generate matrix complete ({seq} job(s)). In mock mode the images are "
          "Pillow placeholders; run with OFFLINE_AI_EXECUTION_MODE=real on the GPU box "
          "for real renders + real VRAM (DV-077..DV-081).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
