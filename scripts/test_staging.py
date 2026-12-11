"""Real-hardware smoke test: Image Studio **Virtual Staging** (Tasks 3.2-3.4) --
furnish / restyle / exterior, Place My Furniture and multi-view -- through the
real endpoints, one job per command.

Run from the repo root with ComfyUI, the structure maps and the VLM in real mode
(`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`; with `comfy=real`
alone the M-LSD line and depth maps stay mock, and without `vlm=real` furnish /
restyle get the mock VLM's pixel-colour floor phrase and a reference only its
colours; the script prints a warning for each):

    python scripts/test_staging.py furnish   --image ROOM [--reference REF]
    python scripts/test_staging.py restyle   --image ROOM [--reference REF]
    python scripts/test_staging.py exterior  --image HOUSE
    python scripts/test_staging.py place     --image ROOM --furniture PIECE
                                             [--mask MASK | --mask-box L,T,R,B]
    python scripts/test_staging.py multiview --image STAGED [--angles 3]

Each command POSTs to `/api/image_studio/staging/{furnish,restyle,exterior,
place_furniture,multiview}`, polls `GET /api/image_studio/job/{id}`, and prints
`=== ...` summary lines: the job's time, the base quant per pass (Q5_K_S or the
Q4_K_M out-of-memory fallback), the peak-VRAM estimates, and for `place` how many
pixels outside the brushed mask changed (must be 0). The service's own log lines
(the fallback's "Q5_K_S OOM ... retrying on Q4_K_M", "free_memory between ...")
are printed too. The `scripts/staging_demo.py`, `place_furniture_demo.py` and
`multiview_demo.py` demos only work in mock mode; this is their real-mode twin.

The rows it serves (`docs/DEFERRED_VERIFICATION.md`): DV-133..DV-137 (staging),
DV-141..DV-147 (place), DV-148..DV-152 (multi-view). Quality rows need the saved
images looked at; `--expect-q4km` turns the fallback rows (DV-137, DV-145,
DV-151) into an assertion: `meta.base == "Q4_K_M"` and every pass on Q4_K_M.

Options:

    --timeout S        seconds to wait for the whole job (default 1800); also
                       raises ComfyUI's per-prompt limit
                       (config.COMFY_EXECUTION_TIMEOUT_S) to S. A cold start
                       (models not yet in the page cache) wants ~3600
    --seed N           the sampler seed (default: random; the job meta records it)
    --size PX          the working long edge (config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE,
                       default 1024): the photo is fitted to it, aspect kept
    --out DIR          save the result(s), the job's intermediate files, the source
                       and line map (staging, for the DV-133 overlay) and the meta JSON
    --expect-q4km      fail unless the job finished on the Q4_K_M fallback
    --style / --room / --palette / --lora      the staging selections (furnish,
                       restyle, exterior, multiview)
    --reference PATH   furnish/restyle/exterior: a style reference (the VLM
                       describes it and the description replaces the palette)
    --furniture PATH   place: the furniture product photo
    --mask PATH        place: a brushed mask (white = where the piece goes)
    --mask-box L,T,R,B place: instead of --mask, a rounded box in fractions of the
                       room photo (default 0.30,0.55,0.62,0.95)
    --object TEXT / --placement KEY            place: the piece's name and where it sits
    --angles N         multiview: how many extra angles (default config, 3)

To force a genuine CUDA out-of-memory error for the fallback rows, start ComfyUI
with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` and hold VRAM in a second process
(`docs/PROJECT_STATUS.md` §6 practical notes). The app's own VRAM pre-check reads
the Model Manager estimate here, not the card, so a held block does not refuse
the job.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# Allow `python scripts/test_staging.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
DEFAULT_TIMEOUT_S = 1800.0
DEFAULT_MASK_BOX = (0.30, 0.55, 0.62, 0.95)
STAGING_MODES = ("furnish", "restyle", "exterior")
# Where each job keeps its intermediate files (the service's per-job dirs under
# the session temp folder, wiped when the product is left).
_JOB_DIRS = {"staging": "staging_results", "place": "place_furniture",
             "multiview": "multiview"}


def data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def png_data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_box(text: str) -> Tuple[float, float, float, float]:
    try:
        parts = tuple(float(p) for p in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"bad box {text!r}: {exc}") from exc
    if len(parts) != 4 or not all(0.0 <= p <= 1.0 for p in parts) \
            or parts[0] >= parts[2] or parts[1] >= parts[3]:
        raise argparse.ArgumentTypeError(
            f"bad box {text!r}: want L,T,R,B fractions in 0..1 with L<R and T<B")
    return parts  # type: ignore[return-value]


def box_mask(size: Tuple[int, int], box: Sequence[float]):
    """A brushed-looking placement mask: a white rounded box on black, the size
    of the room photo (the mask's size is the size cue)."""
    from PIL import Image, ImageDraw

    w, h = size
    mask = Image.new("L", (w, h), 0)
    left, top, right, bottom = box
    ImageDraw.Draw(mask).rounded_rectangle(
        [int(w * left), int(h * top), int(w * right), int(h * bottom)],
        radius=max(4, min(w, h) // 40), fill=255,
    )
    return mask.convert("RGB")


def changed_outside_mask(result_png: bytes, source_png: bytes, mask_png: bytes) -> Tuple[int, int]:
    """(pixels outside the mask that differ from the source, pixels outside the
    mask) -- the Place My Furniture "untouched outside the mask" guarantee. The
    mask is the job's own working-size mask, binarised like the service does."""
    from PIL import Image, ImageChops

    with Image.open(io.BytesIO(result_png)) as opened:
        result = opened.convert("RGB")
    with Image.open(io.BytesIO(source_png)) as opened:
        source = opened.convert("RGB")
    with Image.open(io.BytesIO(mask_png)) as opened:
        mask = opened.convert("L")
    if source.size != result.size:
        source = source.resize(result.size, Image.LANCZOS)
    if mask.size != result.size:
        mask = mask.resize(result.size, Image.NEAREST)
    outside = mask.point(lambda v: 255 if v < 128 else 0)
    diff = ImageChops.difference(result, source).convert("L").point(lambda v: 255 if v else 0)
    changed = ImageChops.multiply(diff, outside)
    return sum(changed.histogram()[1:]), sum(outside.histogram()[1:])


def build_request(args: argparse.Namespace) -> Tuple[str, dict]:
    """(endpoint path, JSON payload) for the chosen case."""
    base = "/api/image_studio/staging"
    payload: dict = {"image": data_url(args.image)}
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.case in STAGING_MODES or args.case == "multiview":
        for key in ("style", "room", "palette", "lora"):
            if getattr(args, key) is not None:
                payload[key] = getattr(args, key)
    if args.case in STAGING_MODES:
        if args.reference is not None:
            payload["reference"] = data_url(args.reference)
        return f"{base}/{args.case}", payload
    if args.case == "place":
        from PIL import Image

        payload["furniture"] = data_url(args.furniture)
        if args.mask is not None:
            payload["mask"] = data_url(args.mask)
        else:
            with Image.open(args.image) as room:
                payload["mask"] = png_data_url(box_mask(room.size, args.mask_box))
        if args.object is not None:
            payload["object"] = args.object
        if args.placement is not None:
            payload["placement"] = args.placement
        return f"{base}/place_furniture", payload
    if args.angles is not None:
        payload["angles"] = args.angles
    return f"{base}/multiview", payload


def job_kind(case: str) -> str:
    return "staging" if case in STAGING_MODES else case


def check_fallback(meta: dict) -> List[str]:
    """Why the job is NOT a complete Q4_K_M fallback run ([] = it is)."""
    problems = []
    if meta.get("base") != "Q4_K_M":
        problems.append(f"meta.base={meta.get('base')!r}, expected 'Q4_K_M'")
    if not meta.get("downgraded"):
        problems.append("meta.downgraded is not true")
    passes = meta.get("passes") or []
    if not passes:
        problems.append("meta.passes is empty")
    off = [p for p in passes if p.get("base") != "Q4_K_M"]
    if off:
        problems.append(f"passes not on Q4_K_M: {off}")
    return problems


def vlm_mode_warning(case: str, comfy_mode: str, vlm_mode: str) -> Optional[str]:
    """A real staging render whose floor / reference description comes from the
    MOCK VLM (a pixel-colour stand-in, not what Qwen2.5-VL would say)."""
    if case in STAGING_MODES and comfy_mode == "real" and vlm_mode != "real":
        return ("the VLM is MOCK while ComfyUI is real -- the floor phrase and any "
                "reference description are pixel-colour stand-ins; add vlm=real to "
                "OFFLINE_AI_COMPONENT_MODES")
    return None


def structure_mode_warning(comfy_mode: str, structure_mode: str) -> Optional[str]:
    """A real ComfyUI run whose structure maps are still the mock ones (the
    `structure` component defaults to mock and `comfy=real` does not flip it):
    the render is real, but the line and depth maps steering it are not."""
    if comfy_mode == "real" and structure_mode != "real":
        return ("structure maps are MOCK while ComfyUI is real -- add structure=real "
                "to OFFLINE_AI_COMPONENT_MODES for real M-LSD / Depth-Anything maps")
    return None


def save_outputs(client, args: argparse.Namespace, job_id: str, final: dict) -> None:
    out: Path = args.out
    stem = args.case
    images = final.get("images") or []
    for i, img in enumerate(images):
        name = f"{stem}_after.png" if len(images) == 1 else f"{stem}_angle_{i:02d}.png"
        (out / name).write_bytes(base64.b64decode(img["data_url"].split(",", 1)[1]))
        print(f"=== saved {out / name}", flush=True)
    meta = final.get("meta") or {}
    (out / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    key = (meta.get("structure") or {}).get("upload_key")
    if key:
        for kind in ("source", "line", "depth"):
            resp = client.get(f"/api/image_studio/staging/structure/{key}/map/{kind}")
            if resp.status_code == 200:
                (out / f"{stem}_{kind}.png").write_bytes(resp.content)
    job_dir = session.get_store().temp_dir(PRODUCT_ID) / _JOB_DIRS[job_kind(args.case)] / job_id
    if job_dir.is_dir():
        dest = out / f"{stem}_job"
        dest.mkdir(exist_ok=True)
        for path in sorted(job_dir.glob("*.png")):
            shutil.copy2(path, dest / path.name)
        print(f"=== job files -> {dest}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=[*STAGING_MODES, "place", "multiview"])
    parser.add_argument("--image", type=Path, required=True,
                        help="the room photo (multiview: the staged still)")
    parser.add_argument("--reference", type=Path, default=None,
                        help="furnish/restyle/exterior: style reference (described by the VLM)")
    parser.add_argument("--furniture", type=Path, default=None, help="place: the furniture photo")
    parser.add_argument("--mask", type=Path, default=None, help="place: the brushed mask")
    parser.add_argument("--mask-box", type=parse_box, default=DEFAULT_MASK_BOX, metavar="L,T,R,B",
                        help="place: a box mask in fractions of the photo (when no --mask)")
    parser.add_argument("--object", default=None, help="place: the piece's name for the prompt")
    parser.add_argument("--placement", default=None, help="place: where it sits (a preset key)")
    parser.add_argument("--style", default=None)
    parser.add_argument("--room", default=None)
    parser.add_argument("--palette", default=None)
    parser.add_argument("--lora", default=None, help="a style LoRA file in the app's LoRA store")
    parser.add_argument("--angles", type=int, default=None, help="multiview: extra angles")
    parser.add_argument("--seed", type=int, default=None, help="sampler seed (default: random)")
    parser.add_argument("--size", type=int, default=None, metavar="PX",
                        help="working long edge (default config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                        help=f"seconds to wait for the job (default {DEFAULT_TIMEOUT_S:.0f})")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="save the results, job files, maps and meta here")
    parser.add_argument("--expect-q4km", action="store_true",
                        help="fail unless the job finished on the Q4_K_M fallback")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.case == "place" and args.furniture is None:
        parser.error("place needs --furniture")
    if args.reference is not None and args.case not in STAGING_MODES:
        parser.error("--reference applies to furnish/restyle/exterior only")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "httpcore", "websockets", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    saved = (config.COMFY_EXECUTION_TIMEOUT_S, config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE)
    if args.timeout > config.COMFY_EXECUTION_TIMEOUT_S:  # one ComfyUI prompt may run as long
        config.COMFY_EXECUTION_TIMEOUT_S = args.timeout
    if args.size is not None:
        config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE = args.size
    print(f"=== case={args.case} comfy={config.component_mode('comfy')} "
          f"structure={config.component_mode('structure')} "
          f"extra_args={' '.join(config.COMFY_EXTRA_ARGS) or '-'} "
          f"working_edge={config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE} "
          f"comfy_timeout={config.COMFY_EXECUTION_TIMEOUT_S:.0f}s job_timeout={args.timeout:.0f}s "
          f"seed={args.seed}", flush=True)
    for warning in (structure_mode_warning(config.component_mode("comfy"),
                                           config.component_mode("structure")),
                    vlm_mode_warning(args.case, config.component_mode("comfy"),
                                     config.component_mode("vlm"))):
        if warning:
            print(f"=== WARNING: {warning}", flush=True)

    # The VRAM pre-check reads the Model Manager estimate, not the card: a block
    # held by a second process (to force a real OOM) must not refuse the job.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    path, payload = build_request(args)
    manager = model_manager.get_manager()
    manager.release_all()
    rc = 0
    try:
        with TestClient(app) as client:
            client.post(f"/api/products/{PRODUCT_ID}/activate")
            t0 = time.time()
            print(f"=== POST {path} start {t0:.0f}", flush=True)
            response = client.post(path, json=payload)
            if response.status_code != 200:
                print(f"=== FAIL HTTP {response.status_code} {response.text}", flush=True)
                return 1
            job_id = response.json()["id"]
            if not jobs.join(job_id, timeout=args.timeout):
                print(f"=== FAIL job {job_id} not finished within {args.timeout:.0f}s", flush=True)
                return 1
            final = client.get(f"/api/image_studio/job/{job_id}").json()
            meta = final.get("meta") or {}
            print(f"=== status={final['status']} error={final.get('error')!r} "
                  f"{time.time() - t0:.0f}s end {time.time():.0f} phase={final.get('phase')!r}",
                  flush=True)
            if final["status"] != "complete":
                rc = 1
            else:
                print(f"=== base={meta.get('base')!r} downgraded={meta.get('downgraded')} "
                      f"seed={meta.get('seed', (meta.get('staging') or meta.get('place') or {}).get('seed'))} "
                      f"est_peak={meta.get('est_peak_vram_gb')} "
                      f"est_stacked={meta.get('est_stacked_vram_gb')} "
                      f"freed_between={meta.get('freed_between_passes')}", flush=True)
                for p in meta.get("passes") or []:
                    print(f"===   pass {p}", flush=True)
                if meta.get("describe"):
                    print(f"=== describe {meta['describe']}", flush=True)
                if meta.get("staging"):
                    print(f"=== prompt {meta['staging'].get('prompt')!r}", flush=True)
                if args.out is not None:
                    save_outputs(client, args, job_id, final)
                if args.case == "place":
                    key = (meta.get("structure") or {}).get("upload_key")
                    job_dir = (session.get_store().temp_dir(PRODUCT_ID)
                               / _JOB_DIRS["place"] / job_id)
                    src = client.get(f"/api/image_studio/staging/structure/{key}/map/source")
                    mask_file = job_dir / "place_mask.png"
                    if src.status_code == 200 and mask_file.is_file():
                        result_png = base64.b64decode(
                            final["images"][0]["data_url"].split(",", 1)[1])
                        changed, total = changed_outside_mask(
                            result_png, src.content, mask_file.read_bytes())
                        print(f"=== outside-mask pixels changed: {changed} of {total} "
                              f"({'UNTOUCHED' if changed == 0 else 'CHANGED'})", flush=True)
                        if changed:
                            rc = 1
                    else:
                        print("=== outside-mask check skipped (source or mask missing)", flush=True)
                if args.expect_q4km:
                    problems = check_fallback(meta)
                    print("=== Q4_K_M FALLBACK " + ("OK" if not problems
                                                     else "FAIL: " + "; ".join(problems)),
                          flush=True)
                    if problems:
                        rc = 1
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S, config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE = saved
        manager.release_all()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
