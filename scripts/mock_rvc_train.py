"""mock_rvc_train.py -- the sandbox stand-in for an RVC training run.

`dev_phases/01_SANDBOX_WORKFLOW.md` §5 "Training tasks": orchestration +
progress parsing + UI are sandbox-testable against a MOCK TRAINER PROCESS --
"a script that emits FluxGym/RVC-shaped log lines". This is that script for
Task 5.4: `backend/products/audio_studio/voice_convert.py` launches it as a
REAL subprocess (with the app's own interpreter) when
`config.component_mode("rvc") == "mock"`, once per pipeline STEP, so the
multi-step subprocess launch, the line-by-line stdout reader, the RVC
progress/epoch/loss regexes, cancellation (terminate), failure surfacing, and
the `.pth` + `.index` collection all exercise the exact code paths the real
RVC pipeline will use in Phase 8.

Two phases mirror RVC's real pipeline:

  * ``--phase preprocess_extract`` -- the WebUI's "process data" + "feature
    extraction" steps: preprocess (slice/resample) then RMVPE f0 + HuBERT
    feature extraction, with `progress N/M` counters.
  * ``--phase train_index`` -- the "train model" + "train feature index"
    steps: `====> Epoch: N` lines carrying `loss_gen=X` (mirroring RVC's
    train.py), then index building, writing a VALID minimal `.pth` (a real ZIP
    archive -- the exact container torch.save produces, so a header-sniffing
    consumer treats it like a real checkpoint) and a `.index` blob.

Stdlib only; OS-agnostic; never imports backend.* (it must behave like the
external process it stands in for).
"""

from __future__ import annotations

import argparse
import io
import pickle
import struct
import sys
import time
import zipfile
from pathlib import Path


def emit(line: str) -> None:
    print(line, flush=True)  # line-buffered so the parent's reader sees each line live


def write_minimal_pth(path: Path, output_name: str, epochs: int) -> None:
    """A structurally valid torch `.pth`: a ZIP archive (``PK\\x03\\x04`` magic)
    laid out like torch.save's output (``archive/data.pkl`` + ``version``), so a
    header-sniffing consumer (voice_convert._looks_like_torch_pth) accepts it.
    The pickled payload is a small dict of RVC-shaped metadata -- NOT real
    weights."""
    payload = {
        "config": [output_name, epochs],
        "info": "mock RVC voice model (scripts/mock_rvc_train.py -- sandbox stand-in, not trained weights)",
        "sr": "40k",
        "f0": 1,
        "version": "v2",
    }
    buffer = io.BytesIO()
    pickle.dump(payload, buffer, protocol=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{output_name}/data.pkl", buffer.getvalue())
        zf.writestr(f"{output_name}/version", "3\n")


def write_minimal_index(path: Path, output_name: str) -> None:
    """A small binary `.index` blob with a FAISS-flavoured fourcc header, so the
    library lists it as a retrieval index and the download endpoint serves it.
    NOT a real FAISS IVF index (built for real in Phase 8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(b"IVFl")  # FAISS-style fourcc so the file "looks like" an index
        fh.write(struct.pack("<i", 768))  # v2 feature dim
        fh.write(f"mock-index:{output_name}".encode("utf-8"))
        fh.write(b"\x00" * 64)


def run_preprocess_extract(exp_dir: Path, step_delay: float) -> int:
    """Emit RVC-shaped preprocess + f0/feature-extraction log lines."""
    total = 8
    emit("INFO:mock-rvc:start preprocess")
    for i in range(1, total + 1):
        if step_delay > 0:
            time.sleep(step_delay)
        emit(f"INFO:mock-rvc:preprocess progress {i}/{total} (slicing + resampling)")
    emit("INFO:mock-rvc:end preprocess")
    emit("INFO:mock-rvc:extract f0 feature using rmvpe")
    for i in range(1, total + 1):
        if step_delay > 0:
            time.sleep(step_delay)
        emit(f"INFO:mock-rvc:f0 progress {i}/{total}")
    emit("INFO:mock-rvc:extract feature (HuBERT) all-feature")
    for i in range(1, total + 1):
        emit(f"INFO:mock-rvc:feature progress {i}/{total}")
    emit("INFO:mock-rvc:feature extraction done")
    return 0


def run_train_index(
    exp_dir: Path,
    output_name: str,
    epochs: int,
    steps_per_epoch: int,
    output_pth: Path,
    output_index: Path,
    step_delay: float,
    fail: bool,
) -> int:
    """Emit RVC-shaped per-epoch training lines + index building, then write the
    `.pth` + `.index`."""
    emit(f"INFO:mock-rvc:training is started -- {epochs} epoch(s), {steps_per_epoch} step(s)/epoch")
    total_steps = max(1, epochs * steps_per_epoch)
    step = 0
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            step += 1
            if step_delay > 0:
                time.sleep(step_delay)
        # Decay 3.6 -> ~1.4 with a deterministic wobble, like a real generator loss.
        loss = 3.6 - 2.2 * (epoch / epochs) + (0.05 if epoch % 3 == 0 else 0.0)
        emit(f"INFO:mock-rvc:====> Epoch: {epoch}, loss_gen={loss:.3f}, loss_disc={loss + 0.4:.3f}")
        if fail and epoch >= max(1, epochs // 2):
            emit("Traceback (most recent call last):")
            emit("RuntimeError: mock RVC training failure (--fail)")
            return 1

    emit("INFO:mock-rvc:building index (adding index)")
    write_minimal_index(output_index, output_name)
    emit(f"INFO:mock-rvc:saving final ckpt {output_pth}")
    write_minimal_pth(output_pth, output_name, epochs)
    emit("INFO:mock-rvc:model saved.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock RVC trainer (sandbox stand-in)")
    parser.add_argument("--phase", required=True, choices=["preprocess_extract", "train_index"])
    parser.add_argument("--exp-dir", required=True, help="the RVC experiment/run dir")
    parser.add_argument("--output-name", default="mock-voice")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=4)
    parser.add_argument("--output-pth", default="")
    parser.add_argument("--output-index", default="")
    parser.add_argument("--step-delay", type=float, default=0.0)
    parser.add_argument("--fail", action="store_true",
                        help="exit non-zero mid-run (failure-path testing)")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if args.phase == "preprocess_extract":
        return run_preprocess_extract(exp_dir, args.step_delay)
    return run_train_index(
        exp_dir,
        args.output_name,
        args.epochs,
        args.steps_per_epoch,
        Path(args.output_pth) if args.output_pth else exp_dir / "outputs" / f"{args.output_name}.pth",
        Path(args.output_index) if args.output_index else exp_dir / "outputs" / f"{args.output_name}.index",
        args.step_delay,
        args.fail,
    )


if __name__ == "__main__":
    sys.exit(main())
