"""Task 6.3 mock-mode demo: Atelier -> PPT Maker, end to end.

Run from the repo root:

    python scripts/demo_ppt_maker.py

Reproduces the Task-6.3 manual test in the sandbox (`EXECUTION_MODE="mock"`):
a 10-slide deck with 3 generated images, rendered to an editable .pptx (and a
PDF when a headless LibreOffice is on PATH, else the documented pptx-only
fallback). It drives the exact `/api/atelier/ppt_maker/*` calls
`frontend/js/atelier_ppt_maker.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network).

Logging is turned up so the Model Manager's ENGINE SWAPS -- the Task-6.3
"engine swaps logged correctly" evidence -- are visible: the VLM authors the
outline, then Flux draws the slide images, then Flux is RELEASED. Never two
heavy engines co-resident.

It also exercises the SCHEMA-RETRY path (a malformed-then-valid stub reply
through the REAL `VLMDeckAuthor`) and the KB-GROUNDED path (a document ingested
into an isolated KB, then grounded source notes), so the two "Done when" items
that need proving beyond the happy path are shown here too.

Only the engine touchpoints (VLM / ComfyUI-Flux) are mocked; the schema
validation + auto-retry, the KB grounding, the python-pptx render (a REAL,
openable, editable file), the theme system, and the PDF capability gate are all
REAL code paths. Image QUALITY, real VLM authoring, and REAL LibreOffice PDF
conversion are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md).

Writes the rendered .pptx (and .pdf if produced) to a temp dir and prints the
paths so you can open them in PowerPoint / LibreOffice Impress.
"""

from __future__ import annotations

import asyncio
import base64
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.ppt_maker import jobs, outline as ol  # noqa: E402

BASE = "/api/atelier/ppt_maker"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def poll(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


def demo_schema_retry() -> None:
    """Drive the REAL VLMDeckAuthor with a malformed-then-valid stub so the
    auto-retry path (Task-6.3 "schema retry path exercised") is shown."""
    rule("Schema retry: a malformed first reply is corrected on retry")

    class Stub:
        def __init__(self, replies):
            self._replies = list(replies)
            self.calls = 0

        async def chat(self, messages, **kwargs):
            self.calls += 1
            return self._replies.pop(0) if self._replies else "not json"

    valid = ol.deck_to_json(ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=8).normalized()))
    stub = Stub(['{"title":"broken","slides":[]}', valid])  # empty slides -> retry
    author = ol.VLMDeckAuthor(stub, max_retries=2)
    deck = asyncio.run(author.author(ol.DeckSpec(topic="Widgets", slide_count=8)))
    print(f"  attempts made: {stub.calls} (1 malformed + 1 corrected)")
    print(f"  final deck valid: {ol.validate_deck(deck) == []}, slides: {len(deck['slides'])}")


def demo_kb_grounding(client: TestClient) -> None:
    """Ingest a doc into an isolated KB and author with grounded source notes so
    the Task-6.3 "KB-grounded content works" item is shown."""
    rule("KB grounding: source notes are grounded on the shared Knowledge Base")
    import tempfile as _tf
    from pathlib import Path as _P

    from backend.knowledge_base import kb_service, retrieve

    kb = kb_service.KnowledgeBase(
        store_dir=_P(_tf.mkdtemp()) / "kb",
        retriever=retrieve.Retriever(index_dir=_P(_tf.mkdtemp()) / "index"),
    )
    kb_service._kb = kb  # noqa: SLF001 -- point the singleton at our temp KB
    kb.add(
        filename="nimbus.txt",
        content_type="text/plain",
        data=(
            b"Project Nimbus is our internal rain-forecasting platform. It "
            b"ingests radar data and produces hourly precipitation maps."
        ),
    )
    resp = client.post(
        f"{BASE}/outline",
        json={
            "topic": "Project Nimbus overview",
            "audience": "field teams",
            "slide_count": 8,
            "tone": "professional",
            "source_notes": "rain-forecasting platform radar precipitation maps",
        },
    )
    done = poll(client, resp.json()["id"], timeout=30)
    print(f"  grounded: {done['meta']['grounded']}")
    print(f"  sources:  {[s['name'] for s in done['result']['sources']]}")
    kb_service._kb = None  # noqa: SLF001 -- reset the singleton for the main demo


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    client = TestClient(app)

    demo_schema_retry()
    demo_kb_grounding(client)

    rule("1) The form -> outline (VLM authors a 10-slide deck as strict JSON)")
    resp = client.post(
        f"{BASE}/outline",
        json={
            "topic": "Retrieval-Augmented Generation for support teams",
            "audience": "engineers",
            "slide_count": 10,
            "tone": "professional",
        },
    )
    done = poll(client, resp.json()["id"], timeout=30)
    deck = done["result"]["deck"]
    deck_id = deck["id"]
    print(f"  authored '{deck['title']}' -- {len(deck['slides'])} slides "
          f"(backend={done['meta']['backend']})")
    print(f"  slide types: {[s['type'] for s in deck['slides']]}")
    print(f"  image-prompt slides: {[s['index'] for s in ol.image_prompt_slides(deck)]}")

    rule("2) Optional slide images (Flux T2I recipe; batch then release)")
    resp = client.post(f"{BASE}/images", json={"deck_id": deck_id})
    done = poll(client, resp.json()["id"], timeout=60)
    print(f"  generated {done['result']['generated']} slide image(s); "
          f"est VRAM now {manager.estimated_vram_gb():.2f}GB "
          f"(Flux released -> {manager.status()['loaded_models']})")

    rule("3) Render -> editable .pptx (+ PDF via LibreOffice if available)")
    resp = client.post(
        f"{BASE}/render",
        json={"deck_id": deck_id, "theme": "graphite", "include_images": True, "include_pdf": True},
    )
    done = poll(client, resp.json()["id"], timeout=60)
    result = done["result"]

    out_dir = Path(tempfile.mkdtemp(prefix="ppt_maker_demo_"))
    pptx_bytes = base64.b64decode(result["pptx"]["data_url"].split(",", 1)[1])
    pptx_path = out_dir / result["pptx"]["filename"]
    pptx_path.write_bytes(pptx_bytes)
    print(f"  theme:        {result['theme']}")
    print(f"  images:       {result['image_count']} embedded")
    print(f"  .pptx:        {pptx_path}  ({len(pptx_bytes):,} bytes)")
    if result["pdf"]:
        pdf_bytes = base64.b64decode(result["pdf"]["data_url"].split(",", 1)[1])
        pdf_path = out_dir / result["pdf"]["filename"]
        pdf_path.write_bytes(pdf_bytes)
        print(f"  .pdf:         {pdf_path}  ({len(pdf_bytes):,} bytes)")
    else:
        print(f"  .pdf:         (not produced -- documented pptx-only fallback)")
        print(f"                {result['pdf_note']}")

    # Prove the .pptx is a real, openable, editable presentation with notes.
    rule("4) Verify the .pptx opens with editable text, notes, and images")
    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    slides = list(prs.slides)
    text_shapes = sum(
        1 for s in slides for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()
    )
    with_notes = sum(
        1 for s in slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip()
    )
    pictures = sum(1 for s in slides for sh in s.shapes if sh.shape_type == 13)
    print(f"  slides:            {len(slides)}")
    print(f"  editable text runs: {text_shapes}")
    print(f"  slides with notes:  {with_notes}")
    print(f"  embedded pictures:  {pictures}")

    rule("Done -- 10-slide deck with 3 generated images; open the .pptx above")
    manager.release_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
