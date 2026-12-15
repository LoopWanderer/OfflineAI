"""Plain job names and the plain busy message (the owner's decision B8, 2026-12-15).

"The busy (503) message becomes plain, with no internal names. For example, 'Busy:
the Video Studio face swap is still running. Try again when it finishes.' The
internal detail (model keys, product ids, what the load would unload) goes to the
log only. Give each job label a plain, user-facing name."
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from backend import config, job_context, job_names

PRODUCTS_DIR = Path(__file__).resolve().parents[1] / "backend" / "products"

# How each product starts its jobs, as written in the source: the call, and the
# prefix the job's mode gets (Virtual Staging's `_launch_staging("furnish")` makes
# a "staging_furnish" job).
_STARTS = [
    (re.compile(r'new_job\(\s*"([a-z_]+)"'), ""),
    (re.compile(r'new_job\(\s*(?:PRODUCT_ID|JOB_PREFIX),\s*"([a-z_]+)"'), ""),
    (re.compile(r'_start_job\(\s*"([a-z_]+)"'), ""),
    (re.compile(r'_launch_edit_job\(\s*"([a-z_]+)"'), ""),
    (re.compile(r'_launch_control_job\(\s*"([a-z_]+)"'), ""),
    (re.compile(r'_launch_staging\(\s*"([a-z_]+)"'), "staging_"),
]


def _modes_started_in_the_source() -> set[str]:
    modes: set[str] = set()
    for path in PRODUCTS_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for pattern, prefix in _STARTS:
            modes.update(prefix + mode for mode in pattern.findall(text))
    return modes


def test_every_job_the_products_start_has_a_plain_name():
    named = {mode for (_product, mode) in job_names.JOB_NAMES}
    started = _modes_started_in_the_source()
    assert len(started) >= 35  # the scan found the products' jobs (39 modes on 2026-12-15)
    # STRUCTURE_MODE is a constant ("staging_structure"); the scan can't see it.
    assert "staging_structure" in named
    assert started - named == set(), "a job without a plain name in backend/job_names.py"


def test_the_plain_names_have_no_internal_names():
    # Product ids and most model keys have an underscore; the rest are jargon
    # ("vlm", "stt"), apart from "music" and "video", which are plain words.
    jargon = {key for key in config.MODEL_TABLE if "_" not in key} - {"music", "video"}
    assert jargon >= {"vlm", "stt", "tts"}
    for (product_id, mode), name in job_names.JOB_NAMES.items():
        assert product_id in job_names.PRODUCT_NAMES
        assert name.startswith("the "), name
        assert "_" not in name, name
        assert not any(re.search(rf"\b{word}\b", name, re.I) for word in jargon), name
        message = job_names.busy_message(name)
        assert message == f"Busy: {name} is still running. Try again when it finishes."


def test_the_owners_example():
    name = job_names.plain_name(config.VIDEO_STUDIO_PRODUCT_ID, "faceswap")
    assert job_names.busy_message(name) == (
        "Busy: the Video Studio face swap is still running. Try again when it finishes.")


def test_an_unknown_job_never_shows_an_internal_id():
    assert job_names.plain_name("image_studio", "some_new_mode") == "an Image Studio job"
    assert job_names.plain_name("atelier_wedding", "new_kind") == "a Wedding job"
    assert job_names.plain_name("some_new_product", "x") == "another job"
    assert job_context.JobTicket(product_id="some_new_product").description == "another job"


def _label_seen_by(run_in_thread, join, job, **kwargs) -> str:
    seen = []
    run_in_thread(job, lambda: seen.append(job_context.current().label), **kwargs)
    assert join(job.id, 10)
    return seen[0]


@pytest.mark.parametrize("runner", [
    "image", "audio", "video", "text_hub", "wedding", "language_teacher", "brand_designer",
])
def test_every_runner_names_its_job_plainly(runner, monkeypatch, tmp_path):
    from backend import session

    monkeypatch.setattr(session.get_store(), "tmp_root", tmp_path / "session_tmp")
    if runner == "image":
        from backend.products.image_studio import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("staging_furnish"))
        assert label == "the Virtual Staging furnish"
    elif runner == "audio":
        from backend.products.audio_studio import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("transcribe"))
        assert label == "the Audio Studio transcription"
    elif runner == "video":
        from backend.products.video_studio import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("faceswap"))
        assert label == "the Video Studio face swap"
    elif runner == "text_hub":
        from backend.products.text_hub import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("text_hub", "novel"))
        assert label == "the Text Hub novel draft"
    elif runner == "wedding":
        from backend.products.atelier.wedding import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("plan"))
        assert label == "the Wedding plan"
    elif runner == "language_teacher":
        from backend.products.atelier.language_teacher import jobs
        label = _label_seen_by(jobs.run_in_thread, jobs.join, jobs.new_job("author"))
        assert label == "the Language Teacher course authoring"
    else:
        from backend.products.atelier import design_jobs
        label = _label_seen_by(design_jobs.run_in_thread, design_jobs.join,
                               design_jobs.new_job("brand", "logos"),
                               product_id=config.BRAND_PRODUCT_ID)
        assert label == "the Brand Designer logo drawing"
