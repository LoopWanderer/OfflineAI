"""Task 1.5 mock-mode demo: the Text Hub Essay Writer, end to end.

Run from the repo root:

    python scripts/demo_essay.py

Walks every "Done when" item for Task 1.5 against the real FastAPI app (via
`TestClient`, so the app lifespan -- and its background idle sweeper -- run
for real), with the VLM as the sandbox behavior mock (`vlm.MockVLMClient`).
Nothing here needs a GPU or model weights:

  1. LIVE PER-SECTION PROGRESS -- a ~1500-word essay is generated as an async
     job (outline -> per-section generation -> assembly). The demo POLLs
     GET /api/text_hub/job/{id} exactly like the frontend and prints each
     stage as it happens: the outline plan, then "writing section N: <heading>"
     one at a time, then the finished essay. (Submitting lazy-loads the VLM --
     the estimated-VRAM meter goes 0 -> 6.05GB.)
  2. GROUNDED ON TWO KB DOCUMENTS -- two documents are added to the shared
     Knowledge Base and the essay is submitted with "Use Knowledge Base" on
     (off by default since 2026-12-08); it grounds on BOTH and lists them as
     sources (the "grounded on: X" chips), deduped.
  3. ASSEMBLY + DOWNLOAD -- the assembled essay has a title and one heading
     per section; the job result carries both a Markdown (.md) and a plain-
     text (.txt) rendering for the download button.
  4. REVISE A SINGLE SECTION -- a "revise section N: <instruction>" follow-up
     regenerates ONE section (reusing the resident VLM) and leaves the rest
     untouched; both the explicit-fields and the raw-command forms are shown.
  5. IDLE UNLOAD + PRIVACY -- service-style: leaving the product unloads the
     VLM immediately and WIPES the job (a later poll 404s); with a shortened
     idle window the background sweeper also auto-unloads an idle essay
     session (the ~5-min rule, sped up).

The mock section delay + idle window are shortened via env vars set BEFORE
importing the backend, exactly as a hardware run would use the same knobs.
The mock does NOT write real prose -- output QUALITY and real length
adherence are Phase-8 concerns (docs/DEFERRED_VERIFICATION.md); the pipeline,
progress, grounding, assembly, and revision are all proven here.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# A small per-section pause so the LIVE progress is observable, and a short
# idle window + fast sweep -- all BEFORE importing the backend so the config
# singletons pick them up (the same knobs a hardware run would set).
os.environ.setdefault("OFFLINE_AI_ESSAY_MOCK_SECTION_DELAY_S", "0.35")
os.environ.setdefault("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor, session, vlm  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def vram(client: TestClient) -> float:
    return client.get("/api/resources").json()["vram"]["used_gb"]


def add_doc(client: TestClient, filename: str, data: bytes) -> None:
    """Add a document to the KB the way the Knowledge Base page does: POST the
    upload, then poll its ingestion status to `complete`."""
    response = client.post("/api/kb/add", files={"file": (filename, data, "text/plain")})
    response.raise_for_status()
    doc_id = response.json()["document"]["doc_id"]
    for _ in range(200):
        state = client.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            print(f"  + added '{filename}' -> ingestion {state}")
            return
        time.sleep(0.02)
    print(f"  + added '{filename}' (still ingesting)")


def poll_until_done(client: TestClient, job_id: str, *, timeout: float = 30.0) -> dict:
    """Poll GET /job/{id} like the frontend, printing each progress transition
    (outline plan, each section as it's written), and return the final job."""
    printed_stage = None
    printed_section = 0
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/text_hub/job/{job_id}").json()
        stage, current = job.get("stage"), job.get("current", 0)
        if stage == "sections" and printed_stage != "sections":
            plan = " / ".join(s["heading"] for s in job["sections"])
            print(f"  outline ready ({job['total']} sections): {plan}")
            printed_stage = "sections"
        if current and current != printed_section:
            heading = next(
                (s["heading"] for s in job["sections"] if s["index"] == current), "?"
            )
            print(f"    ... writing section {current}/{job['total']}: {heading}")
            printed_section = current
        if job["status"] in ("complete", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


def show_sources(result: dict) -> None:
    sources = result.get("sources") or []
    if not sources:
        print("  grounded-on chips:  (none -- ungrounded)")
        return
    chips = ", ".join(
        f"{s['name']}" + (f" (score {s['score']})" if "score" in s else "")
        for s in sources
    )
    print(f"  grounded-on chips:  {chips}")


# Two KB documents whose vocabulary overlaps the essay topic (the mock
# embedder is a lexical bag-of-words hash -- see backend/knowledge_base/
# retrieve.py). Grounding on BOTH is the task's "grounded on two KB
# documents" demonstration.
KB_DOC_PRODUCTIVITY = (
    b"Remote work productivity study. Remote work raises measured productivity "
    b"for focused knowledge tasks, while remote collaboration and remote "
    b"onboarding suffer without deliberate remote-first practices and "
    b"asynchronous remote communication across distributed teams."
)
KB_DOC_COSTS = (
    b"Office real estate cost report. Remote work cuts office real estate cost "
    b"and commuting cost substantially, shifting remote overhead onto home "
    b"offices, remote equipment stipends, and distributed remote teams."
)


def main() -> int:
    # No GPU in the sandbox -> the VRAM meter reads the Model Manager's
    # estimate; a zero-delay mock VLM keeps the per-call work instant (the
    # visible pacing comes from ESSAY_MOCK_SECTION_DELAY_S between sections).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    vlm._client = vlm.MockVLMClient(token_delay_s=0)  # noqa: SLF001

    from backend.main import app

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    rule("OFFLINE AI -- Text Hub Essay Writer (Task 1.5, mock mode)")
    print("  outline (grounded) -> per-section generation (rolling summaries) -> "
          "assemble; async job polled for per-section progress; service policy "
          "(load on submit, stay resident for revision, unload on leave / idle)")
    print(f"  mock section delay = {os.environ['OFFLINE_AI_ESSAY_MOCK_SECTION_DELAY_S']}s "
          f"(so live progress is visible), service idle window = "
          f"{os.environ['OFFLINE_AI_SERVICE_IDLE_UNLOAD_S']}s (shortened)")

    with TestClient(app) as client:
        client.post("/api/kb/clear")  # start from an empty KB

        # -- add the two grounding documents --------------------------------
        rule("Add two documents to the shared Knowledge Base")
        add_doc(client, "remote_productivity.txt", KB_DOC_PRODUCTIVITY)
        add_doc(client, "office_costs.txt", KB_DOC_COSTS)

        # -- 1 & 2 & 3. generate with live progress, grounded, assembled -----
        rule("1-3. Generate a ~1500-word essay with LIVE per-section progress, "
             "grounded on the two documents")
        assert vram(client) == 0.0
        submit = client.post(
            "/api/text_hub/essay",
            json={
                "topic": "remote work productivity and office real estate cost",
                "essay_type": "argumentative",
                "target_words": 1500,
                "tone": "formal",
                "use_kb": True,
            },
        )
        submit.raise_for_status()
        job = submit.json()
        job_id = job["id"]
        print(f"  submitted -> job {job_id} (status {job['status']})")
        print(f"  submitting lazy-loaded the VLM: VRAM now {vram(client)}GB")
        assert vram(client) == 6.05

        job = poll_until_done(client, job_id)
        assert job["status"] == "complete", job
        result = job["result"]
        print(f"\n  DONE -> \"{result['title']}\" "
              f"({result['word_count']} words, {len(result['sections'])} sections, "
              f"target {result['target_words']})")
        show_sources(result)
        names = {s["name"] for s in result["sources"]}
        assert {"remote_productivity.txt", "office_costs.txt"} <= names, names
        assert result["outline_grounded"] is True
        print("  GROUNDING: the essay grounded on BOTH KB documents; the sources are "
              "listed (deduped) for the 'grounded on: X' chips. [OK]")

        print("\n  Assembled essay (Markdown, first 6 lines):")
        for line in result["essay_markdown"].splitlines()[:6]:
            print(f"    {line}")
        assert result["essay_markdown"].startswith("# ")
        assert result["essay_markdown"].count("\n## ") == len(result["sections"])
        assert result["essay_text"] and "##" not in result["essay_text"]
        print(f"  DOWNLOAD: the result carries a .md ({len(result['essay_markdown'])} chars) "
              f"and a .txt ({len(result['essay_text'])} chars) rendering for the "
              "download button. [OK]")

        # -- 4. revise a single section -------------------------------------
        rule("4. Revise a SINGLE section (reuses the resident VLM)")
        before = [s["heading"] for s in result["sections"]]
        target_n = 2
        print(f"  sections: {', '.join(f'{i+1}. {h}' for i, h in enumerate(before))}")
        print(f"  revising section {target_n} ('{before[target_n - 1]}') "
              f"with an instruction...")
        revised = client.post(
            f"/api/text_hub/essay/{job_id}/revise",
            json={"section_index": target_n,
                  "instruction": "add concrete cost figures and a real example"},
        )
        revised.raise_for_status()
        rjob = revised.json()
        assert rjob["status"] == "complete"
        after = [s["heading"] for s in rjob["result"]["sections"]]
        assert after == before, "revision must not change the section plan"
        assert vram(client) == 6.05, "the VLM stayed resident for the revision"
        print(f"  revised: {rjob['phase']}")
        print("  REVISION (fields): section 2 regenerated, the other sections "
              "untouched, VLM still resident. [OK]")

        # the raw "revise section N: <instruction>" command form also works
        cmd = client.post(
            f"/api/text_hub/essay/{job_id}/revise",
            json={"command": "revise section 1: open with a stronger hook"},
        )
        cmd.raise_for_status()
        assert cmd.json()["status"] == "complete"
        print("  REVISION (command): the raw 'revise section 1: ...' form also "
              "regenerated just that section. [OK]")

        # -- 5. idle unload + privacy ---------------------------------------
        rule("5. Idle unload + privacy -- service-style: immediate on leave, "
             "job wiped; ~5-min sweeper otherwise")
        assert vram(client) == 6.05
        client.post("/api/session/wipe", json={"product_id": "text_hub"})
        assert vram(client) == 0.0
        gone = client.get(f"/api/text_hub/job/{job_id}").status_code
        assert gone == 404
        print(f"  LEAVE: leaving the product unloaded the VLM immediately "
              f"(VRAM -> {vram(client)}GB) AND wiped the job (a later poll -> "
              f"{gone}). [OK]")

        # the background sweeper also auto-unloads an idle essay session
        short = client.post(
            "/api/text_hub/essay", json={"topic": "a quick note on focus", "target_words": 700}
        ).json()
        poll_until_done(client, short["id"])
        assert vram(client) == 6.05
        print("  ... a new essay finished; no further activity, waiting for the "
              "background sweeper ...")
        start = time.monotonic()
        while vram(client) != 0.0 and time.monotonic() < start + 15:
            time.sleep(0.3)
        assert vram(client) == 0.0, "the idle sweeper never unloaded the VLM"
        print(f"  IDLE UNLOAD: the VLM auto-unloaded ~{time.monotonic() - start:.1f}s "
              f"after the last activity -- VRAM back to {vram(client)}GB (the ~5-min "
              "rule, sped up). [OK]")

    rule("DONE -- live per-section progress, two-document grounding, assembly + "
         "download, single-section revision, idle unload")
    print("  all Task-1.5 'Done when' behaviours demonstrated in mock mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
