"""Mock-mode demo for Task 0.9 -- Knowledge Base store / lifecycle / retrieval.

Run from the repo root:

    python scripts/demo_kb.py

Walks the sandbox-tier "Done when" checks against the REAL Knowledge Base
core (FAISS index + metadata sidecar + manifest + originals on disk + the
path-traversal-safe file server all run for real; only the bge-m3 embedder
is the deterministic feature-hashing sandbox mock, per
dev_phases/01_SANDBOX_WORKFLOW.md §2):

  1. add three .txt files -> each is chunked, embedded, and indexed, with
     the originals stored inside store/originals/<doc_id>/;
  2. query -> the lexically-matching chunk comes back first, with its score
     and source references;
  3. serve an original -> resolved strictly from inside store/ with the
     right content type + inline/attachment disposition;
  4. a path-traversal attempt is refused;
  5. delete one document (index + original) and Clear the rest;
  6. the lifecycle wipe empties the whole store -- proving "restarting the
     server empties the KB".

Everything runs in a scratch store so the repo's real store/ is untouched.
To drive the live HTTP routes instead, run the app and curl them:

    uvicorn backend.main:app
    curl -F 'file=@notes.txt' http://127.0.0.1:8000/api/kb/add
    curl http://127.0.0.1:8000/api/kb/list
    curl -X POST http://127.0.0.1:8000/api/kb/query \
         -H 'Content-Type: application/json' -d '{"text":"...", "k":3}'
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-7s %(name)s: %(message)s",
)

from backend.knowledge_base import file_server, kb_service, lifecycle  # noqa: E402
from backend.knowledge_base.retrieve import MockEmbedder, Retriever  # noqa: E402

FRANCE = ("The capital of France is Paris. Paris sits on the river Seine and "
          "is famous for the Eiffel Tower.")
GERMANY = "Berlin is the capital of Germany and its largest city."
BIOLOGY = "Photosynthesis converts sunlight into chemical energy in green plants."


def list_disk(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def main() -> None:
    scratch = Path(__file__).resolve().parent.parent / "kb_store_demo"
    lifecycle.wipe_store(scratch, reason="demo start -- clean slate")

    retr = Retriever(index_dir=scratch / "index", embedder=MockEmbedder())
    kb = kb_service.KnowledgeBase(store_dir=scratch, retriever=retr)

    print("\n>>> 1. add three .txt files -- chunk + embed + index\n")
    for name, text in [("france.txt", FRANCE), ("germany.txt", GERMANY),
                       ("biology.txt", BIOLOGY)]:
        rec = kb.add(filename=name, content_type="text/plain",
                     data=text.encode("utf-8"))
        print(f"    added {name:14s} -> doc {rec.doc_id[:8]}  "
              f"{rec.num_chunks} chunk(s), {rec.size_bytes} bytes")
    print(f"    index stats     : {kb.stats()}")
    print(f"    originals on disk: {list_disk(kb.originals_dir)}")

    print("\n>>> 2. query 'What is the capital of France?' (top 2)\n")
    for i, hit in enumerate(kb.query("What is the capital of France?", k=2), 1):
        print(f"    #{i}  score={hit['score']:+.3f}  doc={hit['doc_id'][:8]}  "
              f"src={hit['source_file']}")
        print(f"        {hit['chunk_text'][:70]}")

    france_id = kb.list_docs()[0].doc_id
    print("\n>>> 3. serve an original strictly from inside store/\n")
    path, record = kb.resolve_original(france_id)
    mime, disposition = file_server.content_type_and_disposition(record.filename)
    print(f"    doc {france_id[:8]} -> {path.relative_to(kb.store_dir)}")
    print(f"    content-type    : {mime}")
    print(f"    disposition     : {disposition} "
          f"({'opens in a browser tab' if disposition == 'inline' else 'downloads'})")

    print("\n>>> 4. a path-traversal attempt is refused\n")
    try:
        file_server.safe_resolve(kb.store_dir, "../../../etc/passwd")
        print("    ERROR: traversal was NOT refused!")
    except file_server.PathTraversalError as exc:
        print(f"    refused: {exc}")

    print("\n>>> 5. delete one document, then Clear the rest\n")
    kb.delete(france_id)
    print(f"    after delete    : {len(kb.list_docs())} document(s), "
          f"{kb.stats()['chunks']} chunk(s)")
    removed = kb.clear()
    print(f"    after clear     : removed {removed}, "
          f"{len(kb.list_docs())} document(s), {kb.stats()['chunks']} chunk(s)")
    print(f"    originals on disk: {list_disk(kb.originals_dir)}")

    print("\n>>> 6. lifecycle wipe empties the store (restart == empty KB)\n")
    kb.add(filename="fresh.txt", content_type="text/plain", data=b"a new note")
    print(f"    before wipe     : {list_disk(scratch)}")
    lifecycle.wipe_store(scratch, reason="demo -- simulated server stop/start")
    print(f"    after wipe      : {list_disk(scratch)}  "
          f"(only README.md survives the wipe)")

    # tidy up the scratch store so the demo leaves nothing behind
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    print("\n    demo scratch store removed. Done.\n")


if __name__ == "__main__":
    main()
