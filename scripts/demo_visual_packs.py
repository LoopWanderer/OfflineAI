"""Mock-mode demo for Task 0.13 -- optional KB visual packs (SigLIP-2 + ColQwen2.5).

Run from the repo root:

    python scripts/demo_visual_packs.py

Walks the sandbox-tier "Done when" checks against the REAL plumbing (the second
FAISS index, the rank-fusion blend, the Model-Manager VLM-unload load-swap, page
rendering/storage, resolve_media grounding), with only the embedding VECTORS
mocked (dev_phases/01_SANDBOX_WORKFLOW.md §2):

  1. FLAGS OFF -> nothing changes: an image ingests with NO second index and a
     query returns exactly the bge-m3 text hits.
  2. SigLIP-2 ON -> a query by VISUAL description ("a bright red round shape")
     finds an image whose bge-m3 caption never mentions red/circle (surfaced via
     the SigLIP visual channel, blended with the text hits).
  3. ColQwen2.5 ON -> ingesting a chart-heavy PDF prints the Model Manager
     swap sequence (VLM-unload -> ColQwen load -> index pages -> ColQwen unload
     -> reload nothing) and page hits return, grounded on the stored page image.

Everything runs in a scratch store so the repo's real store/ is untouched. The
real google/siglip2 + vidore/colqwen2.5 weights and the real GPU swap are
deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md).
"""

from __future__ import annotations

import io
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from backend import model_manager  # noqa: E402
from backend.knowledge_base import colqwen_index, kb_service  # noqa: E402
from backend.knowledge_base.retrieve import (  # noqa: E402
    MockEmbedder, Retriever, SiglipVisualStore,
)


def make_image(color: str) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(img).ellipse((90, 60, 230, 180), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(pages_text) -> bytes:
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages_text)
    objs = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{' '.join(f'{4 + i} 0 R' for i in range(n))}] "
            f"/Count {n} >>"),
        (3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]
    for i, text in enumerate(pages_text):
        objs.append((4 + i, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                            f"/Resources << /Font << /F1 3 0 R >> >> "
                            f"/Contents {4 + n + i} 0 R >>"))
        stream = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET"
        objs.append((4 + n + i,
                     f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
    objs.sort()
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objs:
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    m = max(o[0] for o in objs)
    out.write(f"xref\n0 {m + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for num in range(1, m + 1):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {m + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def banner(text: str) -> None:
    print(f"\n{'=' * 74}\n>>> {text}\n{'=' * 74}")


def main() -> None:
    scratch = Path(__file__).resolve().parent.parent / "kb_visual_packs_demo"
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "index").mkdir(parents=True)
    (scratch / "README.md").write_text("demo store\n")

    # --- 1. FLAGS OFF: nothing changes -------------------------------------
    banner("1. FLAGS OFF (default) -- the KB is unchanged")
    retr = Retriever(index_dir=scratch / "index", embedder=MockEmbedder())
    kb_off = kb_service.KnowledgeBase(store_dir=scratch, retriever=retr)
    kb_off.add(filename="mystery.png", content_type="image/png", data=make_image("red"))
    kb_off.add(filename="berlin.txt", content_type="text/plain",
               data=b"Berlin is the capital of Germany.")
    siglip_file = scratch / "index" / "kb_siglip.faiss"
    colqwen_file = scratch / "index" / "kb_colqwen.faiss"
    print(f"    second index files created? SigLIP={siglip_file.exists()} "
          f"ColQwen={colqwen_file.exists()}  (both should be False)")
    off_hits = kb_off.query("capital of Germany", k=3)
    print(f"    query returns {len(off_hits)} text hit(s); "
          f"retrieval_sources tagged? "
          f"{'retrieval_sources' in (off_hits[0].get('metadata') or {})}  (should be False)")

    # Fresh scratch for the ON demos.
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "index").mkdir(parents=True)
    (scratch / "README.md").write_text("demo store\n")

    # --- 2. SigLIP-2 ON: found by look, not by caption ---------------------
    banner("2. SigLIP-2 ON -- find an image by how it LOOKS")
    retr = Retriever(index_dir=scratch / "index", embedder=MockEmbedder())
    siglip = SiglipVisualStore(index_dir=scratch / "index", enabled=True)
    kb = kb_service.KnowledgeBase(store_dir=scratch, retriever=retr, siglip_store=siglip)
    img_rec = kb.add(filename="mystery.png", content_type="image/png", data=make_image("red"))
    for i, topic in enumerate([
        "Berlin is the capital of Germany.",
        "Photosynthesis converts sunlight into energy in plants.",
        "The quarterly stock market report rose on Tuesday.",
        "Mount Everest is the tallest mountain on Earth.",
    ]):
        kb.add(filename=f"note{i}.txt", content_type="text/plain", data=topic.encode())

    caption = [c for c in kb.retriever.query("image", k=10)
               if c["doc_id"] == img_rec.doc_id][0]["chunk_text"]
    print(f"    the image's bge-m3 caption: {caption[:88]!r}")
    print("    (note: it never contains the words 'red' or 'circle')")
    print("\n    query: 'a bright red round shape'")
    for h in kb.query("a bright red round shape", k=4):
        tag = "IMAGE" if h["doc_id"] == img_rec.doc_id else "text "
        print(f"      [{tag}] score={h['score']:.4f}  "
              f"sources={h['metadata'].get('retrieval_sources')}")
    print("    -> the red image is surfaced via the SigLIP visual channel, "
          "not its caption words.")

    # --- 3. ColQwen2.5 ON: the VLM-unload load-swap ------------------------
    banner("3. ColQwen2.5 ON -- visual-PDF indexing via the VLM-unload swap")
    manager = model_manager.get_manager()
    print(">>> a prior chat left the VLM resident (acquire 'knowledge_base' -> vlm)\n")
    manager.acquire("knowledge_base", ["vlm"])
    print(f"    BEFORE: {manager.status()}\n")

    colq = colqwen_index.ColqwenPageStore(
        index_dir=scratch / "index", store_dir=scratch, manager=manager, enabled=True)
    kb_colq = kb_service.KnowledgeBase(store_dir=scratch, retriever=retr, colqwen_store=colq)
    print(">>> ingest a chart-heavy PDF -- WATCH THE MODEL MANAGER SWAP LOG:\n")
    kb_colq.add(
        filename="charts.pdf", content_type="application/pdf",
        data=make_pdf(["Quarterly revenue chart: Q3 grew 20 percent year over year.",
                       "Expense breakdown table by department and quarter."]),
    )
    print(f"\n    AFTER:  {manager.status()}  (reload nothing -- VLM lazy-reloads next use)")
    print(f"    ColQwen page index now holds {colq.count()} page(s).")
    print("\n    query: 'revenue growth chart'")
    for h in kb_colq.query("revenue growth chart", k=3):
        if h["media_type"] == "pdf_page":
            grounded = kb_colq.resolve_media([h])[0].get("media_path", "")
            print(f"      [PAGE {h['metadata']['page']}] score={h['score']:.4f}  "
                  f"sources={h['metadata'].get('retrieval_sources')}")
            print(f"                grounded on: {Path(grounded).name} "
                  f"(the stored page image)")

    manager.release_all()
    shutil.rmtree(scratch, ignore_errors=True)
    print("\n    demo scratch store removed. Done.\n")


if __name__ == "__main__":
    main()
