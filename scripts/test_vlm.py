"""Task 0.6 acceptance script: text + image prompts through the VLM.

Run from the repo root:

    python scripts/test_vlm.py [--image PATH] [--stream]

What it does, in order:

1. prints the execution mode and the resource snapshot (VRAM/RAM);
2. lazy-loads the VLM through the Model Manager (in real mode this
   spawns `engines/llama_cpp/llama-server.exe` with the Qwen2.5-VL
   backbone + mmproj and waits for readiness);
3. (a) asks a TEXT question and prints the answer;
4. (b) asks a question about a local test IMAGE and prints the answer
   (default: a generated 800x600 white canvas with a solid red circle,
   so the expected real answer is unambiguous -- "a red circle");
5. prints the resource snapshot again (on the GPU machine: confirm VRAM
   stays under 16GB here);
6. releases everything via the Model Manager and prints the final
   snapshot (on the GPU machine: confirm VRAM returns to baseline).

Sandbox (EXECUTION_MODE="mock"): no subprocess, no weights -- the mock
client answers deterministically and the memory guard still runs for
real. On the dev GPU machine set OFFLINE_AI_EXECUTION_MODE=real (and
flip COMPONENT_MODE["vlm"], or rely on the global) and paste the output
back -- rows DV-009..DV-012 in docs/DEFERRED_VERIFICATION.md.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

# Allow `python scripts/test_vlm.py` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor, vlm  # noqa: E402

TEXT_QUESTION = "In one short sentence: what is the capital of France?"
IMAGE_QUESTION = (
    "What shape and what colour do you see in this image? "
    "Answer in one short sentence."
)


def make_test_image() -> Path:
    """A deterministic local test image: solid red circle on white.

    Generated on the fly (works on the offline production machine too)
    into the system temp dir; --image overrides it with any local file.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((250, 150, 550, 450), fill="red")
    path = Path(tempfile.gettempdir()) / "offline_ai_vlm_test_image.png"
    image.save(path)
    return path


def print_resources(label: str) -> None:
    res = resource_monitor.get_resources()
    print(
        f"[resources] {label}: "
        f"VRAM {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB, "
        f"RAM {res['ram']['used_gb']:.2f}/{res['ram']['total_gb']:.2f}GB"
    )


async def ask(client, label: str, messages: list, stream: bool) -> None:
    print(f"\n=== {label} ===")
    if stream:
        print("answer (streamed): ", end="", flush=True)
        async for token in client.chat_stream(messages):
            print(token, end="", flush=True)
        print()
    else:
        answer = await client.chat(messages)
        print(f"answer: {answer}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--image", type=Path, default=None,
        help="local image to ask about (default: generated red-circle test image)",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="use the streaming API for both questions",
    )
    args = parser.parse_args()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('vlm')={config.component_mode('vlm')}")
    print(f"memory guard: max {config.VLM_MAX_IMAGES_PER_PROMPT} images/prompt, "
          f"max {config.VLM_MAX_VIDEO_FRAMES} video frames, "
          f"{config.VLM_IMAGE_MAX_LONG_EDGE}px max long edge")
    print_resources("baseline (before load)")

    # Lazy-load the VLM the same way every feature handler does: through
    # the Model Manager. In real mode this starts llama-server (readiness
    # is awaited inside) -- never start it any other way.
    manager = model_manager.get_manager()
    status = manager.acquire("text_hub", ["vlm"])
    print(f"[model manager] after acquire: {status}")
    print_resources("VLM loaded")

    client = vlm.get_client()

    # (a) text-only question.
    await ask(client, "TEXT PROMPT", [vlm.make_text_message("user", TEXT_QUESTION)],
              args.stream)

    # (b) question about a local image (base64 data: URL; the memory
    # guard downscales it to the configured long edge before sending).
    image_path = args.image if args.image is not None else make_test_image()
    print(f"\n[image] using local test image: {image_path}")
    data_url = vlm.image_file_to_data_url(image_path)
    await ask(
        client, "IMAGE PROMPT",
        [vlm.make_image_message(IMAGE_QUESTION, data_url)],
        args.stream,
    )
    print_resources("during/after image prompt (must stay < 16GB on the GPU box)")

    # Stop via the Model Manager -- the release path the dashboard button
    # uses. On the GPU machine, VRAM must return to baseline here.
    manager.release_all()
    print(f"[model manager] after release_all: {manager.status()}")
    print_resources("after release_all (must be back at baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
