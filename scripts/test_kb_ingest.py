"""Task 0.10 acceptance script: multi-modal Knowledge Base ingestion.

Run from the repo root:

    python scripts/test_kb_ingest.py [--keep]

What it does, in order:

1. prints the execution mode, the VLM memory guard, and the resource
   snapshot (VRAM/RAM);
2. builds an isolated Knowledge Base store in a temp dir;
3. ingests ONE sample of each media type through the real async pipeline
   (`stage_upload` -> background `run_ingest`), polling the progress state
   the frontend polls (`GET /api/kb/status/{doc_id}`) and printing each
   stage (parsing / captioning keyframes / transcribing audio / ...);
     - DOCUMENT: a 2-page PDF (page numbers kept in metadata),
     - IMAGE: a red circle on white (VLM-captioned),
     - VIDEO: keyframes captioned + audio transcribed (faster-whisper),
     - AUDIO: a tone WAV transcribed (timestamped segments);
4. runs a QUERY per media type and prints the top hit;
5. for the IMAGE, resolves the hit back to the ORIGINAL file and asks the
   VLM a question with the ACTUAL pixels attached -- the grounded-on-the-
   image answer the task's "Done when" calls for;
6. prints the resource snapshot again and releases all VRAM via the Model
   Manager.

Sandbox (EXECUTION_MODE="mock"): no GPU, no weights. The VLM captioner is
the deterministic mock, whisper is the deterministic mock transcriber, and
video keyframes are synthesized (no OpenCV/ffmpeg) -- so the whole pipeline
runs end-to-end and the plumbing (parse/chunk/index/progress/resolve_media)
is exercised for real, but captions/transcripts are placeholders.

On the dev GPU machine set OFFLINE_AI_EXECUTION_MODE=real (real VLM +
faster-whisper + real keyframe decode) and paste the output back --
docs/DEFERRED_VERIFICATION.md rows DV-019..DV-023.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

# Give the MOCK captioner/transcriber a small per-stage pause so a sandbox
# run visibly advances through captioning/transcription (no effect in real
# mode, where those stages are naturally slow). Set before importing config.
os.environ.setdefault("OFFLINE_AI_KB_MOCK_INGEST_STAGE_DELAY_S", "0.12")

# Allow `python scripts/test_kb_ingest.py` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor, vlm  # noqa: E402
from backend.knowledge_base import ingest, kb_service  # noqa: E402
from backend.knowledge_base.retrieve import Retriever, build_embedder  # noqa: E402


# ---------------------------------------------------------------------------
# Sample media builders (all generated in-process; work offline)
# ---------------------------------------------------------------------------


def make_pdf(pages_text) -> bytes:
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n_pages = len(pages_text)
    page_start, content_start = 4, 4 + len(pages_text)
    kids = " ".join(f"{page_start + i} 0 R" for i in range(n_pages))
    objs = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"),
        (3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]
    for i, text in enumerate(pages_text):
        objs.append((page_start + i,
                     f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     f"/Resources << /Font << /F1 3 0 R >> >> "
                     f"/Contents {content_start + i} 0 R >>"))
        stream = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET"
        objs.append((content_start + i,
                     f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
    objs.sort()
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objs:
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    max_obj = max(o[0] for o in objs)
    out.write(f"xref\n0 {max_obj + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for num in range(1, max_obj + 1):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {max_obj + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def make_png() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (800, 600), "white")
    ImageDraw.Draw(image).ellipse((250, 150, 550, 450), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(seconds=4.0, rate=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(
            struct.pack("<h", int(2500 * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(int(rate * seconds))
        ))
    return buf.getvalue()


def make_mp4() -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 256


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def print_resources(label: str) -> None:
    res = resource_monitor.get_resources()
    print(f"[resources] {label}: "
          f"VRAM {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB, "
          f"RAM {res['ram']['used_gb']:.2f}/{res['ram']['total_gb']:.2f}GB")


def ingest_with_progress(kb: kb_service.KnowledgeBase, *, filename: str,
                         content_type: str, data: bytes) -> str:
    """Stage the upload, run ingestion in the background pool, and poll the
    progress state (exactly what the frontend polls), printing each stage."""
    record = kb.stage_upload(filename=filename, content_type=content_type, data=data)
    doc_id = record.doc_id
    print(f"\n=== INGEST {filename}  (media_type={record.media_type}, "
          f"doc={doc_id[:8]}) ===")
    kb_service.schedule_ingest(kb, doc_id)
    progress = ingest.get_progress()
    seen = None
    deadline = time.time() + 300
    while time.time() < deadline:
        job = progress.get(doc_id)
        if job is None:
            time.sleep(0.05)
            continue
        stamp = (job.stage, round(job.progress, 2))
        if stamp != seen:
            seen = stamp
            detail = f" -- {job.detail}" if job.detail else ""
            print(f"  [{job.progress * 100:5.1f}%] {job.state:10s} {job.stage}{detail}")
        if job.state in ("complete", "error"):
            break
        time.sleep(0.05)
    final = kb.get_doc(doc_id)
    if final.status == "error":
        job = progress.get(doc_id)
        print(f"  ERROR: {job.error if job else 'unknown'}")
    else:
        print(f"  done: {final.num_chunks} chunk(s) indexed")
    return doc_id


def run_query(kb: kb_service.KnowledgeBase, label: str, question: str, k: int = 3):
    print(f"\n--- QUERY [{label}] {question!r} ---")
    hits = kb.query(question, k=k)
    if not hits:
        print("  (no hits)")
        return []
    for i, hit in enumerate(hits):
        meta = hit.get("metadata") or {}
        loc = ""
        if "page" in meta:
            loc = f" p.{meta['page']}"
        elif "timecode" in meta:
            loc = f" @{meta['timecode']}s"
        elif "start" in meta:
            loc = f" [{meta['start']}-{meta['end']}s]"
        text = hit["chunk_text"].replace("\n", " ")
        print(f"  #{i + 1} score={hit['score']:+.3f} {hit['media_type']}{loc}: "
              f"{text[:90]}")
    return hits


async def ask_grounded_on_image(kb: kb_service.KnowledgeBase, hits) -> None:
    """The task's headline check: resolve an image hit back to the ORIGINAL
    file and ask the VLM a question with the ACTUAL pixels attached, so the
    answer is grounded on the image -- not just its indexed caption."""
    resolved = kb.resolve_media(hits)
    image_hit = next((h for h in resolved if h.get("media_path")), None)
    if image_hit is None:
        print("  (no resolvable image/keyframe in the top hits)")
        return
    media_path = image_hit["media_path"]
    print(f"\n=== GROUNDED IMAGE ANSWER (pixels from {Path(media_path).name}) ===")
    data_url = vlm.image_file_to_data_url(media_path)
    question = ("Answer using ONLY this image. What shape and colour is in it? "
                "One short sentence.")
    message = vlm.make_image_message(question, data_url)
    answer = await vlm.get_client().chat([message], max_images=1)
    print(f"  Q: {question}")
    print(f"  A: {answer}")
    print("  (mock mode returns a deterministic caption; on the GPU machine "
          "this names a red circle -- grounded on the actual pixels.)")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", action="store_true",
                        help="keep the temp KB store instead of deleting it")
    args = parser.parse_args()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"vlm={config.component_mode('vlm')}, "
          f"whisper={config.component_mode('whisper')}, "
          f"embeddings={config.component_mode('embeddings')}")
    print(f"memory guard: max {config.VLM_MAX_IMAGES_PER_PROMPT} images/prompt, "
          f"{config.VLM_IMAGE_MAX_LONG_EDGE}px long edge; keyframe every "
          f"{config.KB_VIDEO_KEYFRAME_INTERVAL_S}s (max "
          f"{config.KB_VIDEO_MAX_KEYFRAMES}); chunk ~{config.KB_CHUNK_TOKENS} tok")
    print_resources("baseline (before any ingestion)")

    store = Path(tempfile.mkdtemp(prefix="offline_ai_kb_ingest_"))
    (store / "README.md").write_text("acceptance-run store\n", encoding="utf-8")
    retriever = Retriever(index_dir=store / "index", embedder=build_embedder())
    kb = kb_service.KnowledgeBase(store_dir=store, retriever=retriever)
    print(f"[kb] isolated store at {store}")

    try:
        # (1) ingest one sample of each media type, showing progress.
        ingest_with_progress(
            kb, filename="capitals.pdf", content_type="application/pdf",
            data=make_pdf([
                "Paris is the capital of France and sits on the river Seine.",
                "Berlin is the capital of Germany and its largest city.",
            ]),
        )
        image_doc = ingest_with_progress(
            kb, filename="red_circle.png", content_type="image/png",
            data=make_png(),
        )
        ingest_with_progress(
            kb, filename="clip.mp4", content_type="video/mp4", data=make_mp4(),
        )
        ingest_with_progress(
            kb, filename="tone.wav", content_type="audio/wav",
            data=make_wav(seconds=10.0),
        )

        print_resources("after ingestion (VLM + whisper resident under "
                        "'knowledge_base')")
        print(f"[model manager] {model_manager.get_manager().status()}")

        # (2) a query per media type.
        run_query(kb, "document", "What is the capital of France?")
        image_hits = run_query(kb, "image", "an image of a shape")
        run_query(kb, "video", "keyframe or transcript from the clip")
        run_query(kb, "audio", "what is said in the audio")

        # (3) the grounded-on-the-actual-image answer.
        asyncio.run(ask_grounded_on_image(kb, image_hits or kb.query("image", k=3)))

        # (4) release everything (the dashboard Release VRAM path).
        print()
        print_resources("before release_all")
        model_manager.get_manager().release_all()
        print(f"[model manager] after release_all: "
              f"{model_manager.get_manager().status()}")
        print_resources("after release_all (back to baseline)")
        _ = image_doc  # (documented: resolve_media already used its stored pixels)
        return 0
    finally:
        if args.keep:
            print(f"\n[kb] store kept at {store}")
        else:
            shutil.rmtree(store, ignore_errors=True)
            print(f"\n[kb] temp store removed ({store})")


if __name__ == "__main__":
    raise SystemExit(main())
