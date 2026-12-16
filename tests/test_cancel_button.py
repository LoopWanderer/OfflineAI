"""The Cancel button beside every job's progress bar (P, the owner 2026-12-16).

It stops that job alone, the page says so, the job doesn't load its model again, and where
a job can't stop at once the page says that too."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config, job_context, model_manager, session, vlm
from backend.knowledge_base import ingest, kb_service
from backend.main import app
from backend.products.atelier import design_jobs
from backend.products.atelier.language_teacher import jobs as lesson_jobs
from backend.products.atelier.wedding import jobs as wedding_jobs
from backend.products.audio_studio import jobs as audio_jobs
from backend.products.audio_studio import music
from backend.products.image_studio import jobs as image_jobs
from backend.products.text_hub import jobs as text_jobs
from backend.products.video_studio import jobs as video_jobs
from tests.test_job_cancel import store  # noqa: F401 -- the fixture
from tests.test_kb_ingest import make_kb, make_wav

client = TestClient(app)
STOPPED = "Stopped: you cancelled it."


class Running:
    """A job at work: `step()` lets its worker go on to its next checkpoint."""

    def __init__(self, job, start, after=lambda: None):
        self.job, self.after = job, after
        self.started, self.go = threading.Event(), threading.Event()
        self.ended_with = None
        start(job, self._work)
        assert self.started.wait(10)

    def _work(self):
        self.started.set()
        self.go.wait(10)
        try:
            job_context.check_cancelled()
            self.after()
        except BaseException as exc:
            self.ended_with = exc
            raise

    def cancel(self):
        return client.post(f"/api/jobs/{self.job.id}/cancel").json()

    def public(self):
        return self.job.to_public()

    def finish(self):
        self.go.set()
        wait_for(lambda: not [t for t in job_context.open_tickets() if t.job_id == self.job.id])


def wait_for(done, seconds=20):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.01)


# Every kind of job in the app: how it is made, how it is started.
KINDS = {
    "text_hub": (lambda: text_jobs.new_job("text_hub", "essay"), text_jobs.run_in_thread),
    "image_studio": (lambda: image_jobs.new_job("generate"), image_jobs.run_in_thread),
    "audio_studio": (lambda: audio_jobs.new_job("tts"), audio_jobs.run_in_thread),
    "video_studio": (lambda: video_jobs.new_job("style"), video_jobs.run_in_thread),
    "language_teacher": (lambda: lesson_jobs.new_job("author"), lesson_jobs.run_in_thread),
    "wedding": (lambda: wedding_jobs.new_job("plan"), wedding_jobs.run_in_thread),
    "brand_designer": (lambda: design_jobs.new_job("bd", "logos"),
                       lambda job, worker: design_jobs.run_in_thread(
                           job, worker, product_id="atelier_brand_designer")),
}


@pytest.mark.parametrize("kind", KINDS)
def test_cancel_stops_that_job_alone_and_says_so(store, kind):  # noqa: F811
    make, start = KINDS[kind]
    stopped, other = Running(make(), start), Running(make(), start)
    try:
        assert stopped.cancel() == {"stopped": True, "message": STOPPED}
        seen = stopped.public()  # at once, not when its worker notices
        assert seen["status"] in ("cancelled", "error") and seen["error"] == STOPPED
        assert other.public()["status"] not in ("cancelled", "error") and not other.public()["error"]
        assert stopped.cancel() == {"stopped": False, "message": ""}  # a second click
    finally:
        stopped.finish()
        other.finish()
    assert isinstance(stopped.ended_with, job_context.JobCancelledError)
    assert other.ended_with is None
    stopped.job.mark_running(phase="late")  # whatever its worker still does, it stays stopped
    assert stopped.public()["error"] == STOPPED


def test_cancelling_a_job_that_is_over_is_no_error():
    assert client.post("/api/jobs/gen-unknown/cancel").json() == {"stopped": False, "message": ""}


def test_results_and_uploads_stay(store):  # noqa: F811
    upload = store.save_upload("image_studio", "photo.png", b"photo")
    store.record_result("image_studio", "before", "a finished picture")
    job = Running(*(f() if i == 0 else f for i, f in enumerate(KINDS["image_studio"])))
    job.cancel()
    job.finish()
    assert upload.read_bytes() == b"photo"
    assert store.get_result("image_studio", "before") == "a finished picture"


def test_a_cancelled_job_does_not_load_its_model_again(store):  # noqa: F811
    manager = model_manager.get_manager()

    def a_later_step():
        try:
            manager.acquire("audio_studio", ["music"])
        except Exception:  # noqa: BLE001 -- a step that goes on without what failed
            manager.acquire("audio_studio", ["stt"])

    job = audio_jobs.new_job("music")
    started, go = threading.Event(), threading.Event()

    def worker():
        started.set()
        go.wait(10)
        a_later_step()
        job.complete()

    audio_jobs.run_in_thread(job, worker)
    assert started.wait(10)
    job_context.cancel_job(job.id)
    go.set()
    assert audio_jobs.join(job.id, 10)
    assert manager.status()["loaded_models"] == []
    assert job.to_public()["status"] == "cancelled"


# --- what stops while its model stays loaded ----------------------------------------------


def test_the_chat_models_reply_is_broken_off(store):  # noqa: F811
    """llama-server stays loaded, so the request itself has to end: it would go on writing
    a whole chapter for nobody, and the next question would wait for it."""
    asked, broken_off = threading.Event(), threading.Event()

    async def server(request):
        asked.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            broken_off.set()
            raise
        return httpx.Response(200, json={"choices": [{"message": {"content": "too late"}}]})

    real = vlm.VLMClient(transport=httpx.MockTransport(server))
    job = text_jobs.new_job("text_hub", "novel")
    text_jobs.run_in_thread(job, lambda: asyncio.run(real.chat([vlm.make_text_message("user", "Write.")])))
    assert asked.wait(10)
    job_context.cancel_job(job.id)
    assert text_jobs.join(job.id, 10)
    assert broken_off.is_set()
    assert job.to_public()["status"] == "cancelled" and job.to_public()["error"] == STOPPED


def test_a_reply_outside_a_job_is_left_alone():
    async def server(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    real = vlm.VLMClient(transport=httpx.MockTransport(server))
    assert asyncio.run(real.chat([vlm.make_text_message("user", "Hi")])) == "Hello"


class SlowSongs(music.MockACEStep):
    """A song that takes as long as the test wants."""

    def __init__(self):
        super().__init__()
        self.singing, self.end = threading.Semaphore(0), threading.Semaphore(0)
        self.at_once = self.most_at_once = 0

    def _render(self, request):
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        self.singing.release()
        self.end.acquire(timeout=20)
        self.at_once -= 1
        return super()._render(request)


@pytest.fixture()
def songs(store, monkeypatch, tmp_path):  # noqa: F811
    engine = SlowSongs()
    monkeypatch.setattr(music, "build_generator", lambda: engine)
    music.reset_generator()
    manager = model_manager.get_manager()
    music.acquire(manager)

    def sing():
        job = audio_jobs.new_job("music")
        request = music.MusicRequest(op=music.OP_GENERATE, prompt="a waltz", duration_s=1.0)

        def worker():
            music.render(request, out_path=tmp_path / f"{job.id}.wav")
            job.complete()

        audio_jobs.run_in_thread(job, worker)
        return job

    engine.sing = sing
    yield engine
    for _ in range(5):
        engine.end.release()
    wait_for(lambda: not job_context.open_tickets("audio_studio"))
    music.reset_generator()


def test_the_page_is_told_that_a_song_can_not_be_broken_off(songs):
    first = songs.sing()
    assert songs.singing.acquire(timeout=10)
    told = client.post(f"/api/jobs/{first.id}/cancel").json()["message"]
    assert told.startswith(STOPPED) and "until this one is finished" in told
    assert first.to_public()["error"] == told
    # The next one waits for it: two renders at once would not fit on the card.
    second = songs.sing()
    assert not songs.singing.acquire(timeout=0.6)
    songs.end.release()
    assert songs.singing.acquire(timeout=10)
    songs.end.release()
    assert audio_jobs.join(second.id, 10)
    assert second.to_public()["status"] == "complete" and songs.most_at_once == 1
    assert first.to_public()["status"] == "cancelled"


def test_the_songs_model_stays_put_until_the_song_is_over(songs):
    manager = model_manager.get_manager()
    job = songs.sing()
    assert songs.singing.acquire(timeout=10)
    job_context.cancel_job(job.id)
    with pytest.raises(model_manager.ModelBusyError):
        manager.acquire("text_hub", ["vlm"])
    songs.end.release()
    assert audio_jobs.join(job.id, 10)
    assert manager.acquire("text_hub", ["vlm"])["loaded_models"] == ["vlm"]


def test_release_vram_does_not_wait_for_the_cancelled_song(songs):
    job = songs.sing()
    assert songs.singing.acquire(timeout=10)
    job_context.cancel_job(job.id)
    job_context.cancel_all()
    manager = model_manager.get_manager()
    manager.release_all()
    assert manager.acquire("text_hub", ["vlm"])["loaded_models"] == ["vlm"]


def test_a_waiting_song_can_be_cancelled_too(songs):
    first = songs.sing()
    assert songs.singing.acquire(timeout=10)
    second = songs.sing()
    told = client.post(f"/api/jobs/{second.id}/cancel").json()["message"]
    assert told == STOPPED  # nothing of it is running yet
    assert audio_jobs.join(second.id, 10)
    assert first.to_public()["status"] != "cancelled"


# --- Knowledge Base documents -------------------------------------------------------------


class SlowWhisper(ingest.MockTranscriber):
    def __init__(self):
        self.listening, self.go = threading.Event(), threading.Event()

    def transcribe(self, path, **kwargs):
        self.listening.set()
        self.go.wait(20)
        return super().transcribe(path, **kwargs)


def test_cancelling_documents_the_one_being_read_and_one_that_waits(store, tmp_path, monkeypatch):  # noqa: F811
    slow = SlowWhisper()
    kb = make_kb(tmp_path)
    monkeypatch.setattr(ingest, "build_transcriber", lambda: slow)
    ingest.reset_transcriber()
    monkeypatch.setattr(config, "KB_INGEST_MAX_WORKERS", 1)
    monkeypatch.setattr(kb_service, "_ingest_executor", None)
    kept = kb.add(filename="kept.txt", content_type="text/plain", data=b"The lighthouse keeper.")
    reading = kb.stage_upload(filename="talk.wav", content_type="audio/wav", data=make_wav(seconds=5.0))
    waiting = kb.stage_upload(filename="notes.txt", content_type="text/plain", data=b"Notes on foghorns.")
    try:
        for doc in (reading, waiting):
            kb_service.schedule_ingest(kb, doc.doc_id)
        assert slow.listening.wait(10)
        for doc in (reading, waiting):
            assert client.post(f"/api/jobs/{doc.doc_id}/cancel").json()["stopped"]
            status = ingest.get_progress().get(doc.doc_id)
            assert status.state == "stopped" and status.error == STOPPED  # at once
    finally:
        slow.go.set()
    wait_for(lambda: not job_context.open_tickets("knowledge_base"))
    for doc in (reading, waiting):
        record = kb.get_doc(doc.doc_id)
        assert (record.status, record.note, record.num_chunks) == ("stopped", STOPPED, 0)
        assert kb.resolve_original(doc.doc_id)[0].is_file()  # the upload stays
        assert ingest.get_progress().get(doc.doc_id).state == "stopped"
    assert {h["doc_id"] for h in kb.query("foghorns transcript lighthouse", k=50)} == {kept.doc_id}
    ingest.reset_transcriber()


# --- the pages ----------------------------------------------------------------------------

# A server whose jobs run until they are cancelled.
JOBS = """
let running = {}, n = 0;
const stopped = 'Stopped: you cancelled it.';
const job = (id) => ({ id, status: running[id] ? 'running' : 'cancelled', state: running[id] ? 'processing' : 'stopped',
  phase: 'Working', stage: 'reading', progress: 0.4, sections: [], meta: {}, error: running[id] ? '' : stopped,
  images: [], result: null });
const answer = (method, path, body) => {
  const cancel = path.match(/^\\/api\\/jobs\\/(.+)\\/cancel$/);
  if (cancel) { delete running[cancel[1]]; return { stopped: true, message: stopped }; }
  const known = Object.keys(running).concat(['job1', 'job2']).find((id) => path.endsWith('/' + id));
  if (known) return ATELIER ? { ...job(known), status: running[known] ? 'running' : 'error' } : job(known);
  if (method === 'POST' && STARTS.test(path)) { const id = 'job' + (++n); running[id] = true; return job(id); }
  return MORE(method, path);
};
"""


def page_jobs(starts, more="({})", atelier=False):
    return (f"const STARTS = {starts}, ATELIER = {json.dumps(atelier)}; "
            f"const MORE = (method, path) => {more};") + JOBS


def press_cancel(open_page, page, start, box, error, answers, *, confirm="true"):
    """Start a job on a page, press Cancel beside its bar, and look again."""
    return open_page(f"pages/{page}.html", """
        window.asked = [];
        window.confirm = (q) => { window.asked.push(q); return %s; };
        %s
        await later(1500);
        const box = byId('%s');
        const button = box.querySelector('.job-cancel');
        const before = [shown(box), shown(button), button && button.textContent];
        button.click();
        await later(3000);
        return { before, buttons: box.querySelectorAll('.job-cancel').length, still: shown(box),
                 says: byId('%s').textContent, asked, cancels: calls.filter((c) => c.endsWith('/cancel')) };
    """ % (confirm, start, box, error), answers=answers)


WEDDING_CONFIG = ("""path.endsWith('/wedding/config') ? { plan_kinds: [{ id: 'full', label: 'Full' }],
  invite_styles: [], photo_presets: [], music_presets: [], default_plan_kind: 'full' } : {}""")

PAGES = {
    "text_hub": ("text_hub", "document.querySelector('[data-view=novel]').click(); byId('novel-premise').value = 'A thief.'; byId('novel-form').requestSubmit();",
                 "novel-progress", "novel-error", page_jobs("/\\/novel$/")),
    "translation": ("text_hub", "document.querySelector('[data-view=translate]').click(); "
                    "byId('translate-text').value = 'Tea'; byId('translate-form').requestSubmit();",
                    "translate-progress", "translate-error", page_jobs("/\\/translate\\/start$/")),
    "essay": ("text_hub", "document.querySelector('[data-view=essay]').click(); byId('essay-topic').value = 'Tea'; byId('essay-form').requestSubmit();",
              "essay-progress", "essay-error", page_jobs("/\\/essay$/")),
    "image_studio": ("image_studio", "byId('generate-prompt').value = 'A cat'; "
                     "byId('generate-form').requestSubmit();",
                     "generate-progress", "generate-job-error", page_jobs("/\\/generate$/")),
    "audio_studio": ("audio_studio", "byId('tts-text').value = 'Hello'; byId('tts-form').requestSubmit();",
                     "tts-progress", "tts-job-error", page_jobs("/\\/tts$/")),
    "wedding": ("atelier", "document.querySelector('[data-module=wedding]').click(); await later(500); "
                "byId('wed-plan-form').requestSubmit();",
                "wed-plan-progress", "wed-plan-error", page_jobs("/\\/wedding\\/plan$/", WEDDING_CONFIG, True)),
}


@pytest.mark.parametrize("name", PAGES)
def test_cancel_on_the_page(open_page, name):
    page, start, box, error, answers = PAGES[name]
    seen = press_cancel(open_page, page, start, box, error, answers)
    assert seen["before"] == [True, True, "Cancel"]
    assert seen["cancels"] == ["POST /api/jobs/job1/cancel"] and seen["asked"] == []
    assert seen["says"] == STOPPED and not seen["still"] and seen["buttons"] == 1


def test_every_page_with_a_progress_bar_shows_the_button():
    """Each page follows its jobs in one place, and that place puts the button there."""
    import re
    from pathlib import Path

    pages = Path(__file__).resolve().parents[1] / "frontend"
    for script in sorted((pages / "js").glob("*.js")):
        text = script.read_text(encoding="utf-8")
        if "/job/" not in text and "getJob(" not in text:
            continue  # the memory meter asks again and again too, but for no job
        follows = re.findall(r"function (?:pollJob|poll)\(", text)
        if follows:
            assert text.count("OfflineAI.showCancel(") == len(follows), script.name
    for page in sorted((pages / "pages").glob("*.html")):
        text = page.read_text(encoding="utf-8")
        if "kb-progress" in text or "lt-progress" in text or "vs-progress" in text:
            assert "/js/job_cancel.js" in text, page.name


TRAINING = page_jobs("/never/", """path.endsWith('/subject/train/status')
  ? { active: true, job: (running.job1 = true, job('job1')) } : {}""")


@pytest.mark.parametrize("answer, cancels", [("false", []), ("true", ["POST /api/jobs/job1/cancel"])])
def test_a_training_asks_first(open_page, answer, cancels):
    seen = open_page("pages/image_studio.html", """
        window.asked = [];
        window.confirm = (q) => { window.asked.push(q); return %s; };
        await later(1500);
        const button = byId('subject-train-progress').querySelector('.job-cancel');
        const label = button.textContent;
        button.click();
        await later(500);
        return [label, asked, calls.filter((c) => c.endsWith('/cancel'))];
    """ % answer, answers=TRAINING)
    assert seen == ["Cancel training", ["Stop the training? It can't be resumed, and no LoRA is saved."], cancels]


def test_a_documents_cancel_button_is_beside_its_bar_until_it_ends(open_page):
    seen = open_page("pages/knowledge_base.html", """
        await later(3500);
        const row = document.querySelector('[data-doc-id=job1]');
        const button = row.querySelector('.job-cancel');
        const before = [shown(button), shown(row.querySelector('.kb-progress')),
                        document.querySelector('[data-doc-id=done]').querySelector('.job-cancel')];
        button.click();
        await later(3500);
        const after = document.querySelector('[data-doc-id=job1]');
        return [before, after.querySelector('.job-cancel'), after.querySelector('.kb-badge').textContent,
                after.querySelector('.kb-note').textContent, calls.filter((c) => c.endsWith('/cancel'))];
    """, answers=page_jobs("/never/", """path === '/api/kb/list' ? { stats: {}, max_upload_bytes: 1e9,
        documents: ['job1', 'done'].map((id) => ({ doc_id: id, original_filename: id + '.txt', media_type: 'text',
          size_bytes: 9, num_chunks: 1, url: '/x', status: id === 'done' ? 'complete' : job('job1').state })) } : {}""")
        + "running.job1 = true;")
    assert seen == [[True, True, None], None, "Stopped", STOPPED, ["POST /api/jobs/job1/cancel"]]


def test_a_button_that_fails_can_be_pressed_again(open_page):
    assert open_page("pages/text_hub.html", """
        const button = OfflineAI.cancelButton('job1');
        document.body.append(button);
        button.click();
        await later(200);
        return [button.disabled, button.textContent];
    """, answers="const answer = (m, path) => path.endsWith('/cancel') ? [500, {}] : {};"
    ) == [False, "Couldn't stop it. Try again"]
