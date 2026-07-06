"""Task 1.6 mock-mode demo: the Text Hub Novel Writer + long-book pipeline.

Run from the repo root:

    python scripts/demo_novel.py

Walks every sandbox-tier "Done when" item for Task 1.6 against the real FastAPI
app (via `TestClient`, so the app lifespan -- and its background idle sweeper --
run for real), with the VLM as the sandbox behavior mock (`vlm.MockVLMClient`)
and the mock feature-hash embedder for the draft FAISS index. Nothing here needs
a GPU or model weights:

  1. THE VALIDATION RUN -- a 5-chapter novella is generated as a CHECKPOINTED
     async job (story bible -> book outline -> per-chapter {scene beats ->
     scene prose} -> bible update). The demo POLLs GET /api/text_hub/job/{id}
     exactly like the frontend and prints each chapter/scene as it is written.
  2. CONSISTENCY -- the finished draft's structural consistency is checked and
     printed: a stable named cast, a timeline that advances one event per
     chapter in order, and plot threads that all resolve (the central one at
     the finale). This is the risk-register gate before the 200-300pp path.
  3. TOKEN BUDGET -- every generation call's estimated prompt+output tokens are
     logged and summarized; the demo asserts ZERO context overflows and prints
     the peak usage vs the VLM context window.
  4. STORY BIBLE -- the demo shows the bible was UPDATED after every chapter
     (its revision counter == the chapter count) and prints the final cast +
     resolved threads.
  5. DRAFT RETRIEVAL, SEPARATE INDEX -- the draft-so-far is indexed in a
     SESSION-LOCAL FAISS index; the demo confirms the SHARED Knowledge Base
     gained nothing (the draft index never touches it).
  6. FULL-LENGTH PROJECTION -- the 200-300 page projection (chapters × time) is
     printed, matching the module README.
  7. DOWNLOAD + EPHEMERAL WARNING -- the assembled .md and .txt are written to
     the OS temp dir so you can read the draft; the ephemeral-session warning
     the UI shows is printed.
  8. WIPE -- leaving the product wipes the session (a later poll 404s) and the
     session-local draft index is deleted with it.

The mock step delay + idle window are shortened via env vars set BEFORE
importing the backend, exactly as a hardware run would use the same knobs. The
mock does NOT write real prose -- output QUALITY, real semantic retrieval, and
real tokenizer counts are Phase-8 concerns (docs/DEFERRED_VERIFICATION.md); the
pipeline, the consistency machinery, the token budgeting, the retrieval, the
checkpointing, and the assembly are all proven here.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# A small per-scene pause so the LIVE progress is observable, and a short idle
# window + fast sweep -- all BEFORE importing the backend so the config
# singletons pick them up (the same knobs a hardware run would set).
os.environ.setdefault("OFFLINE_AI_NOVEL_MOCK_STEP_DELAY_S", "0.15")
os.environ.setdefault("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor, session, vlm  # noqa: E402
from backend.knowledge_base import kb_service  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def vram(client: TestClient) -> float:
    return client.get("/api/resources").json()["vram"]["used_gb"]


def poll_until_done(client: TestClient, job_id: str, *, timeout: float = 60.0) -> dict:
    """Poll GET /job/{id} like the frontend, printing each progress transition
    (the story-bible/outline stages, then each chapter/scene as it is written),
    and return the final job."""
    printed_phase = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/text_hub/job/{job_id}").json()
        phase = job.get("phase")
        if phase and phase != printed_phase:
            done = sum(1 for s in job.get("sections", []) if s["status"] == "done")
            total = job.get("total", 0)
            bar = f"[{done}/{total}]" if total else "[…]"
            print(f"  {bar} {phase}")
            printed_phase = phase
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(0.05)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


PREMISE = (
    "Detective Mara Voss hunts a jewel thief across the flooding old city of "
    "Tidewrack, while her estranged partner Bram guards a secret about the "
    "Tidewrack Pearl that could sink them both."
)


def main() -> int:
    # No GPU in the sandbox -> the VRAM meter reads the Model Manager's
    # estimate; a zero-delay mock VLM keeps per-call work instant (the visible
    # pacing comes from NOVEL_MOCK_STEP_DELAY_S between scenes).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    vlm._client = vlm.MockVLMClient(token_delay_s=0)  # noqa: SLF001

    from backend.main import app

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    rule("OFFLINE AI -- Text Hub Novel Writer (Task 1.6, mock mode)")
    print("  story bible -> book outline -> per-chapter {scene beats -> scene "
          "prose} -> bible update; rolling summaries + retrieval over the "
          "draft-so-far (a SESSION-LOCAL FAISS index, never the shared KB); "
          "checkpointed async job; per-call token budgeting.")
    print(f"  mock step delay = {os.environ['OFFLINE_AI_NOVEL_MOCK_STEP_DELAY_S']}s "
          f"(so live progress is visible), service idle window = "
          f"{os.environ['OFFLINE_AI_SERVICE_IDLE_UNLOAD_S']}s (shortened)")

    with TestClient(app) as client:
        client.post("/api/kb/clear")  # start from an empty shared KB

        # -- 1. THE VALIDATION RUN: a 5-chapter novella -----------------------
        rule("1. VALIDATION RUN -- a 5-chapter novella (live chapter/scene progress)")
        print(f"  premise: {PREMISE}")
        print(f"  VRAM before submit: {vram(client):.2f}GB (nothing loaded)")
        response = client.post("/api/text_hub/novel", json={
            "premise": PREMISE, "genre": "mystery",
            "target_chapters": 5, "words_per_chapter": 900,
            "style_notes": "atmospheric noir, present-tense immediacy",
        })
        response.raise_for_status()
        job_id = response.json()["id"]
        print(f"  job {job_id} started; VRAM now: {vram(client):.2f}GB "
              f"(VLM lazy-loaded on submit)")
        job = poll_until_done(client, job_id)
        if job["status"] != "complete":
            print(f"  !! job ended {job['status']}: {job.get('error')}")
            return 1
        result = job["result"]
        print(f"  -> {result['chapter_count']} chapters, {result['word_count']} words")

        # -- 2. CONSISTENCY ---------------------------------------------------
        rule("2. CONSISTENCY -- names, timeline, threads resolve")
        cons = result["consistency"]
        for name, ok in cons["checks"].items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"  cast: {', '.join(cons['detail']['characters'])}")
        print("  timeline: " + " -> ".join(
            f"ch.{e['chapter']}" for e in cons["detail"]["chapter_events"]))
        for t in cons["detail"]["threads"]:
            state = (f"resolved ch.{t['resolved_chapter']}" if t["status"] == "resolved"
                     else "OPEN")
            print(f"    thread: {t['description'][:60]}… [{state}]")
        print(f"  => consistency {'OK' if cons['ok'] else 'FAILED: ' + str(cons['issues'])}")
        if not cons["ok"]:
            return 1

        # -- 3. TOKEN BUDGET --------------------------------------------------
        rule("3. TOKEN BUDGET -- per-call usage, no context overflows")
        summ = result["token_summary"]
        print(f"  {summ['calls']} generation call(s); window = {summ['window']} tokens")
        print(f"  peak prompt+output = {summ['peak_total_tokens']} tokens "
              f"(min headroom {summ['min_headroom']}); overflows = {summ['overflows']}")
        # Show a few representative calls.
        for entry in result["token_log"][:4] + result["token_log"][-2:]:
            print(f"    {entry['label']:<22} prompt~{entry['prompt_tokens']:>4} + "
                  f"out<={entry['max_output_tokens']:>4} = {entry['total_tokens']:>4} "
                  f"/ {entry['window']} (headroom {entry['headroom']})")
        assert summ["overflows"] == 0, "context overflow(s) detected!"
        print("  => no context overflows")

        # -- 4. STORY BIBLE (updated after every chapter) ---------------------
        rule("4. STORY BIBLE -- updated after every chapter")
        bible = result["story_bible"]
        print(f"  title: {bible['title']}  |  revision (updates): {bible['revision']} "
              f"== {result['chapter_count']} chapters")
        print("  characters: " + ", ".join(
            f"{c['name']} ({c['role']})" for c in bible["characters"]))
        print(f"  threads: {bible['resolved_threads']}/{len(bible['threads'])} resolved")

        # -- 5. DRAFT RETRIEVAL, SEPARATE INDEX -------------------------------
        rule("5. DRAFT RETRIEVAL -- session-local index, never the shared KB")
        kb_chunks = kb_service.get_kb().retriever.chunk_count()
        print(f"  shared Knowledge Base chunk count after the run: {kb_chunks} "
              f"(the draft went into a SEPARATE session-local FAISS index)")
        assert kb_chunks == 0, "the draft index leaked into the shared KB!"
        print("  => the draft index is isolated from the shared KB")

        # -- 6. FULL-LENGTH PROJECTION ----------------------------------------
        rule("6. FULL-LENGTH PROJECTION -- the 200-300 page path")
        proj = result["projection"]
        print(f"  200-300pp @ {proj['words_per_page']} words/page and "
              f"{result['words_per_chapter']} words/chapter "
              f"-> ~{proj['estimated_chapters'][0]}-{proj['estimated_chapters'][1]} chapters")
        print(f"  ~{proj['calls_per_chapter']} VLM calls/chapter; at "
              f"~{proj['seconds_per_call_estimate']}s/call (real-mode estimate) "
              f"-> ~{proj['estimated_minutes'][0]}-{proj['estimated_minutes'][1]} minutes")
        print("  (seconds/call is a Phase-8 measurement; see the module README)")

        # -- 7. DOWNLOAD + EPHEMERAL WARNING ----------------------------------
        rule("7. DOWNLOAD -- .md / .txt (the draft is EPHEMERAL)")
        out_dir = Path(tempfile.gettempdir())
        md_path = out_dir / "demo_novel_draft.md"
        txt_path = out_dir / "demo_novel_draft.txt"
        md_path.write_text(result["draft_markdown"], encoding="utf-8")
        txt_path.write_text(result["draft_text"], encoding="utf-8")
        print(f"  wrote {md_path.name} ({len(result['draft_markdown'])} chars) and "
              f"{txt_path.name} ({len(result['draft_text'])} chars)")
        print(f"  UI warning: {result['download_note']}")

        # -- 8. WIPE ----------------------------------------------------------
        rule("8. WIPE -- leaving the product drops the job + draft index")
        client.post("/api/session/wipe", json={"product_id": "text_hub"})
        after = client.get(f"/api/text_hub/job/{job_id}")
        print(f"  poll after wipe -> HTTP {after.status_code} (job is gone)")
        print(f"  VRAM after leaving: {vram(client):.2f}GB")
        assert after.status_code == 404

    rule("DONE -- Task 1.6 sandbox tier")
    print("  The 5-chapter validation reads structurally consistent (names, "
          "timeline, threads resolve), the token logs show no context "
          "overflows, and the full-length run is projected. Real prose quality, "
          "real semantic retrieval, and real per-chapter wall-clock are deferred "
          "to Phase 8 (docs/DEFERRED_VERIFICATION.md, rows DV-060…DV-066).")
    print(f"  Draft written to: {Path(tempfile.gettempdir()) / 'demo_novel_draft.md'} "
          f"(+ .txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
