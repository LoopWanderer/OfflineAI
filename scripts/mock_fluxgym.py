"""mock_fluxgym.py -- the sandbox stand-in for a FluxGym/kohya training run.

`dev_phases/01_SANDBOX_WORKFLOW.md` §5 "Training tasks": orchestration +
progress parsing + UI are sandbox-testable against a MOCK TRAINER PROCESS --
"a script that emits FluxGym/RVC-shaped log lines". This is that script for
Task 2.7: `backend/products/image_studio/subject_train.py` launches it as a
REAL subprocess (with the app's own interpreter) when
`config.component_mode("fluxgym") == "mock"`, so the subprocess launch, the
line-by-line stdout reader, the kohya progress/loss regexes, cancellation
(SIGTERM/terminate), failure surfacing, and the .safetensors collection all
exercise the exact code paths the real `flux_train_network.py` run will use
in Phase 8.

The emitted lines mirror what kohya sd-scripts' flux_train_network.py
actually prints (setup INFO lines, latent/text-encoder caching, `epoch N/M`,
tqdm `steps: P%|...| cur/total [.., avr_loss=X]`, the checkpoint save), and
the output file is a VALID minimal safetensors (8-byte little-endian header
length + JSON header + zeroed tensor buffer) so downstream tooling that
sniffs the header treats it like a real LoRA.

Stdlib only; OS-agnostic; never imports backend.* (it must behave like the
external process it stands in for).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path


def write_minimal_safetensors(path: Path, output_name: str, network_dim: int) -> None:
    """A structurally valid .safetensors: one small fp32 LoRA-shaped tensor
    plus kohya-style __metadata__. Enough for header-sniffing consumers."""
    tensor_bytes = 4 * network_dim * 64  # fp32 [dim, 64]
    header = {
        "__metadata__": {
            "ss_output_name": output_name,
            "ss_network_module": "networks.lora_flux",
            "ss_network_dim": str(network_dim),
            "mock": "scripts/mock_fluxgym.py (sandbox stand-in, not a trained LoRA)",
        },
        "lora_unet_single_blocks_0_linear1.lora_down.weight": {
            "dtype": "F32",
            "shape": [network_dim, 64],
            "data_offsets": [0, tensor_bytes],
        },
    }
    header_json = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        fh.write(b"\x00" * tensor_bytes)


def emit(line: str) -> None:
    print(line, flush=True)  # line-buffered so the parent's reader sees each line live


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock FluxGym/kohya trainer")
    parser.add_argument("--output", required=True, help="target .safetensors path")
    parser.add_argument("--output-name", default="mock-lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=6)
    parser.add_argument("--network-dim", type=int, default=16)
    parser.add_argument("--step-delay", type=float, default=0.0,
                        help="seconds to sleep per step (demo pacing)")
    parser.add_argument("--fail", action="store_true",
                        help="exit non-zero mid-run (failure-path testing)")
    args = parser.parse_args()

    total_steps = args.epochs * args.steps_per_epoch

    # The kohya sd-scripts startup shape (abridged).
    emit("2024-01-01 00:00:00 INFO     Loading settings from command line")
    emit("INFO     Checking the state dict: Diffusers or BFL, dev or schnell")
    emit(f"INFO     t5xxl_max_token_length: 512 / total optimization steps: {total_steps}")
    emit("INFO     caching latents to disk...")
    emit("INFO     caching latents...")
    emit("INFO     cache Text Encoder outputs to disk...")
    emit("INFO     prepare optimizer, data loader etc.")
    emit("INFO     use Adafactor optimizer | relative_step=False scale_parameter=False warmup_init=False")
    emit(f"running training / 学習開始  num examples: {args.steps_per_epoch}")

    step = 0
    for epoch in range(1, args.epochs + 1):
        emit(f"epoch {epoch}/{args.epochs}")
        for _ in range(args.steps_per_epoch):
            step += 1
            if args.step_delay > 0:
                time.sleep(args.step_delay)
            # Decay 0.45 -> ~0.22 with a deterministic wobble, like a real avr_loss.
            loss = 0.45 - 0.23 * (step / total_steps) + (0.006 if step % 3 == 0 else 0.0)
            pct = int(100 * step / total_steps)
            emit(
                f"steps: {pct:3d}%|{'#' * (pct // 10):<10}| {step}/{total_steps} "
                f"[00:{step:02d}<00:00,  1.00s/it, avr_loss={loss:.3f}]"
            )
            if args.fail and step >= max(1, total_steps // 2):
                emit("Traceback (most recent call last):")
                emit("RuntimeError: mock training failure (--fail)")
                return 1

    out = Path(args.output)
    emit(f"INFO     saving checkpoint: {out}")
    write_minimal_safetensors(out, args.output_name, args.network_dim)
    emit("INFO     model saved.")
    emit(f"steps: 100%|{'#' * 10}| {total_steps}/{total_steps} [done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
