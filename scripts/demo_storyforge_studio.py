"""Task 6.4 mock-mode demo: Atelier -> Storyforge Studio, end to end.

Run from the repo root:

    python scripts/demo_storyforge_studio.py

Reproduces the Task-6.4 manual test in the sandbox (`EXECUTION_MODE="mock"`):
an **8-page childbook with one recurring character, rendered in TWO styles**,
then exported as a reportlab PDF picture book and an XTTS narration, plus an
optional short animated clip. It drives the exact `/api/atelier/
storyforge_studio/*` calls `frontend/js/atelier_storyforge_studio.js` makes,
against the real FastAPI app via `TestClient` (no server process, no network).

Logging is turned up so the two headline mechanisms are visible:

  * **The fp8 -> Q5_K_S switch** (§4.2b) -- the first character page renders on
    the fp8 base (no IP-Adapter yet, becomes the character reference); every
    subsequent character page STACKS the IP-Adapter and DROPS to Q5_K_S. You see
    "IP-Adapter stacked -> dropping fp8 -> Q5_K_S" and the Model Manager's base
    swap for pages 2..8, in BOTH styles.
  * **Cross-page character consistency** -- the same canonical description block
    is injected verbatim into every page's prompt (printed once), and one fixed
    per-character-family seed is used across all pages.

Only the engine touchpoints (VLM / ComfyUI-Flux / XTTS / Wan) are mocked; the
story schema + validation + auto-retry, the prompt composition, the base-switch
logic + VRAM sequencing, the reportlab PDF (a REAL openable file), the WAV
narration, and the animated-clip capability gate are all REAL code paths.
Illustration/voice QUALITY, real cross-page identity, and real VRAM are Phase-8
ledger rows (docs/DEFERRED_VERIFICATION.md, DV-223..).

Writes the PDF, the narration WAV, and the clip to a temp dir and prints the
paths so you can open them.
"""

from __future__ import annotations

import base64
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor, session  # noqa: E402
from backend.products.atelier.storyforge_studio import jobs, story as st  # noqa: E402

BASE = "/api/atelier/storyforge_studio"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def poll(client: TestClient, job_id: str, timeout: float = 90.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


def _save_data_url(data_url: str, out_path: Path) -> Path:
    payload = data_url.split(",", 1)[1]
    out_path.write_bytes(base64.b64decode(payload))
    return out_path


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    session.get_store().wipe_all()
    client = TestClient(app)
    out_dir = Path(tempfile.mkdtemp(prefix="storyforge_demo_"))

    rule("1) Write an 8-page childbook (VLM authoring, mock)")
    resp = client.post(
        f"{BASE}/story",
        json={
            "premise": "a small fox who sets out to see the ocean for the first time",
            "page_count": 8,
            "format": "childbook",
            "audience_age": 6,
            "mood": "adventurous",
        },
    )
    story = poll(client, resp.json()["id"])["result"]["story"]
    sid = story["id"]
    hero = story["characters"][0]
    print(f"  title: {story['title']}")
    print(f"  pages: {len(story['pages'])}  |  recurring character: {hero['name']}")
    print(f"  canonical description (injected verbatim into EVERY page prompt):")
    print(f"    “{hero['canonical_description']}”")
    canon = hero["canonical_description"]
    everywhere = all(canon in p["illustration_prompt"] for p in story["pages"])
    print(f"  canonical block present verbatim in all {len(story['pages'])} page prompts: {everywhere}")

    for style in ("pixar_3d", "anime"):
        rule(f"2) Illustrate all pages in style '{style}' (fp8 -> Q5_K_S switch)")
        job = poll(client, client.post(
            f"{BASE}/illustrate", json={"story_id": sid, "style": style}
        ).json()["id"])
        m = job["meta"]
        print(f"  pages illustrated: {m['pages']}")
        print(f"  on fp8 base (page 1, the reference):        {m['fp8_pages']}")
        print(f"  on Q5_K_S base via the IP-Adapter switch:   {m['q5ks_pages']}")
        print(f"  -> the fp8->Q5_K_S switch fired for pages 2..{m['pages']} (see the log lines above)")

    rule("3) Regenerate a single page for a 'miss' (keeps the accepted reference)")
    job = poll(client, client.post(
        f"{BASE}/illustrate",
        json={"story_id": sid, "style": "anime", "page_indices": [3], "variation": 42},
    ).json()["id"])
    img = job["result"]["images"][0]
    print(f"  regenerated page {img['page_index'] + 1}: base={img['base']}, ip_adapter={img['ip_adapter']}, seed={img['seed']}")

    rule("4) Narrate the whole book (XTTS; Higgs auto if the pack is enabled)")
    job = poll(client, client.post(
        f"{BASE}/narrate", json={"story_id": sid, "language": "en"}
    ).json()["id"])
    nr = job["result"]
    wav = _save_data_url(nr["book"]["wav"]["data_url"], out_dir / "book.wav")
    print(f"  engine: {nr['engine']}  |  pages narrated: {len(nr['pages'])}")
    print(f"  book narration WAV: {wav}  ({wav.stat().st_size} bytes)")
    if nr["book"]["mp3"]:
        mp3 = _save_data_url(nr["book"]["mp3"]["data_url"], out_dir / "book.mp3")
        print(f"  book narration MP3: {mp3}")
    else:
        print(f"  MP3: {nr['mp3_note']}")

    rule("5) Export the reportlab picture-book PDF")
    job = poll(client, client.post(f"{BASE}/pdf", json={"story_id": sid}).json()["id"])
    pdf = _save_data_url(job["result"]["pdf"]["data_url"], out_dir / "book.pdf")
    print(f"  picture book PDF: {pdf}  ({pdf.stat().st_size} bytes)")
    print(f"  pages illustrated in the book: {job['result']['illustrated_pages']}/{job['result']['page_count']}")

    rule("6) Optional: a short animated clip from page 1 (capability-gated, mock)")
    job = poll(client, client.post(
        f"{BASE}/video", json={"story_id": sid, "page_index": 0}
    ).json()["id"])
    if job["status"] == "complete":
        clip = job["result"]["clip"]
        ext = Path(clip["filename"]).suffix or ".webp"
        path = _save_data_url(clip["data_url"], out_dir / f"clip{ext}")
        print(f"  animated clip: {path}  ({clip['mime']})")
    else:
        print(f"  clip unavailable: {job['error']}")

    rule("Done — Storyforge Studio ran end to end in mock mode")
    print(f"  Artifacts in: {out_dir}")
    print("  Open book.pdf (picture book), book.wav (narration), clip.webp (animation).")
    print("  Deferred to Phase 8 (real GPU): illustration/voice QUALITY, real")
    print("  cross-page character identity, and VRAM measurement — see")
    print("  docs/DEFERRED_VERIFICATION.md (DV-223..).")

    manager.release_all()
    session.get_store().wipe_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
