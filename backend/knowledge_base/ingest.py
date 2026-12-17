"""ingest.py -- the multi-modal caption-and-index pipeline (Task 0.10).

`01_PROJECT_DESIGN.md` §8.2 and the "Multi-modal RAG" research note in
`02_DEVELOPMENT_PLAN.md`. Every uploaded file is ingested ONCE, behind the
pluggable `Ingestor` interface from Task 0.9 (`kb_service.py`):

- **Documents** (PDF / DOCX / TXT) -> parsed + chunked at ~500 tokens with
  overlap, page numbers kept in metadata (PDF). PDF via pypdf/pdfplumber,
  DOCX via python-docx, TXT direct (`kb_service.PlainTextIngestor`).
- **Images** -> VLM-captioned (`backend/vlm.py`, memory-guarded); the
  caption is indexed and the original image is stored.
- **Video** -> keyframes extracted (OpenCV/ffmpeg, one every N seconds,
  capped), each VLM-captioned; the audio track transcribed with
  faster-whisper (timestamps). Captions + transcript segments are indexed
  with their timecodes.
- **Audio** (mp3/wav/...) -> transcribed with faster-whisper, timestamped
  segments indexed.

**Async + pollable progress.** Ingestion runs off the request thread
(`kb_service` submits `run_ingest` to a small pool); this module owns the
thread-safe progress registry the frontend polls via
`GET /api/kb/status/{doc_id}` (`get_progress()`).

**Whisper and the VLM go through the Model Manager.** Whisper is the small
in-process `stt` model (register a loader/unloader pair); the VLM is the
`llama_server` brain and may already be resident. Both are acquired under
one product id (`config.KB_INGEST_PRODUCT_ID`) so they co-reside for a
video (VLM captions + whisper transcript) instead of the
one-product-at-a-time rule unloading one to load the other.

**Answer-time pixels.** `resolve_media(hits)` turns image / video-keyframe
query hits into the ORIGINAL file path on disk, so a caller (Text Hub,
Phase 1) can attach the actual pixels -- not just the caption text -- to
the VLM prompt.

**Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`).** The engine touchpoints
are behind interfaces with behavior mocks so the whole pipeline runs
end-to-end in `EXECUTION_MODE="mock"`: the VLM captioner is
`vlm.MockVLMClient` (deterministic caption); whisper is `MockTranscriber`
(deterministic timestamped segments derived from the file's probed/
estimated duration); keyframe extraction falls back to synthetic frames
when no video decoder (OpenCV/ffmpeg) is available. Document parsing
(pypdf/pdfplumber/python-docx), chunking, FAISS indexing, the progress
registry, and `resolve_media` all run FOR REAL in the sandbox. Real
whisper transcription quality, real keyframe decode, and grounded VLM
answers on the actual pixels are deferred to Phase 8
(`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import math
import re
import threading
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from backend import config, job_context, model_manager, vlm
from backend.knowledge_base import file_server
from backend.knowledge_base.retrieve import Chunk

log = logging.getLogger("offline_ai.kb.ingest")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class IngestError(RuntimeError):
    """Base class for everything raised by this module."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_async(coro):
    """Run a coroutine to completion from a synchronous (worker-thread)
    context. `run_ingest` executes in a plain thread pool with no event
    loop, so `asyncio.run` is correct there; the fallback handles the rare
    case of being called from inside a running loop (e.g. a sync test)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: Dict[str, object] = {}

    def _runner() -> None:
        box["value"] = asyncio.run(coro)

    thread = threading.Thread(target=_runner)
    thread.start()
    thread.join()
    return box["value"]


def _image_mime(data: bytes, fallback: str = "image/png") -> str:
    """Sniff an image's MIME from its pixels (Pillow), defaulting safely."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").lower()
        if fmt in ("jpeg", "jpg"):
            return "image/jpeg"
        if fmt:
            return f"image/{fmt}"
    except Exception:  # noqa: BLE001 - a bad image just uses the fallback mime
        log.debug("could not sniff image mime; using %s", fallback, exc_info=True)
    return fallback


# ---------------------------------------------------------------------------
# Progress registry -- what GET /api/kb/status/{doc_id} reports
# ---------------------------------------------------------------------------

STATE_QUEUED = "queued"
STATE_PROCESSING = "processing"
STATE_COMPLETE = "complete"
STATE_ERROR = "error"
STATE_STOPPED = "stopped"  # its Cancel button, Release VRAM, or the app's stop


@dataclass
class IngestStatus:
    """The pollable state of one document's ingestion. `progress` is a
    0.0-1.0 fraction; `stage` is a short human label ("captioning
    keyframes", "transcribing audio", ...) the frontend shows."""

    doc_id: str
    filename: str
    media_type: str
    state: str = STATE_QUEUED
    stage: str = "queued"
    progress: float = 0.0
    detail: str = ""
    num_chunks: int = 0
    error: Optional[str] = None
    updated_at: str = field(default_factory=_now_iso)

    def to_public(self) -> dict:
        return asdict(self)


class IngestProgressRegistry:
    """Thread-safe in-memory map of doc_id -> IngestStatus. Ephemeral like
    the rest of the KB: cleared by the lifecycle wipe on server start/stop
    (`reset_progress()`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, IngestStatus] = {}

    def start(self, doc_id: str, *, filename: str, media_type: str) -> None:
        with self._lock:
            self._jobs[doc_id] = IngestStatus(
                doc_id=doc_id, filename=filename, media_type=media_type,
                state=STATE_QUEUED, stage="queued", progress=0.0,
            )

    def update(
        self,
        doc_id: str,
        *,
        state: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        detail: Optional[str] = None,
        num_chunks: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(doc_id)
            if job is None or job.state == STATE_STOPPED:
                return  # a stopped one stays stopped while its worker winds down
            if state is not None:
                job.state = state
            if stage is not None:
                job.stage = stage
            if progress is not None:
                job.progress = round(max(0.0, min(1.0, float(progress))), 4)
            if detail is not None:
                job.detail = detail
            if num_chunks is not None:
                job.num_chunks = num_chunks
            if error is not None:
                job.error = error
            job.updated_at = _now_iso()

    def complete(self, doc_id: str, *, num_chunks: int) -> None:
        self.update(
            doc_id, state=STATE_COMPLETE, stage="complete", progress=1.0,
            num_chunks=num_chunks, detail="",
        )

    def fail(self, doc_id: str, message: str) -> None:
        self.update(doc_id, state=STATE_ERROR, stage="error", error=message)

    def stop(self, doc_id: str, why: str) -> None:
        self.update(doc_id, state=STATE_STOPPED, stage="stopped", error=why)

    def get(self, doc_id: str) -> Optional[IngestStatus]:
        with self._lock:
            job = self._jobs.get(doc_id)
            return None if job is None else IngestStatus(**asdict(job))

    def remove(self, doc_id: str) -> None:
        with self._lock:
            self._jobs.pop(doc_id, None)

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()


_PROGRESS: Optional[IngestProgressRegistry] = None
_PROGRESS_GUARD = threading.Lock()


def get_progress() -> IngestProgressRegistry:
    global _PROGRESS
    with _PROGRESS_GUARD:
        if _PROGRESS is None:
            _PROGRESS = IngestProgressRegistry()
        return _PROGRESS


def reset_progress() -> None:
    """Drop all progress records (called by the lifecycle store wipe)."""
    global _PROGRESS
    with _PROGRESS_GUARD:
        _PROGRESS = None


# ---------------------------------------------------------------------------
# Model-Manager acquisition (VLM captions + whisper transcripts)
# ---------------------------------------------------------------------------


def register_whisper_with_manager(manager: "model_manager.ModelManager") -> None:
    """Register the whisper (`stt`) in-process loader/unloader pair so the
    Model Manager owns its lifecycle. Idempotent: `register_inprocess`
    just (re)sets the callable pair. The loader/unloader drive the shared
    `Transcriber` singleton (real faster-whisper, or the mock)."""
    manager.register_inprocess(
        config.KB_STT_KEY,
        loader=lambda spec: get_transcriber().load(),
        unloader=lambda spec: get_transcriber().unload(),
    )


def acquire_models(keys: Sequence[str]) -> None:
    """Make `keys` resident for KB ingestion through the Model Manager.

    All ingestion shares `config.KB_INGEST_PRODUCT_ID`, so acquiring the
    VLM and then whisper for a video adds whisper alongside the VLM (same
    product -> no unload); switching to a real product later unloads both
    (one-product-at-a-time). In mock mode the manager's mock backends
    stand in -- the acquisition/ordering bookkeeping still runs for real.
    """
    manager = model_manager.get_manager()
    if config.KB_STT_KEY in keys:
        register_whisper_with_manager(manager)
    manager.acquire(config.KB_INGEST_PRODUCT_ID, list(keys))


# ---------------------------------------------------------------------------
# Captioning (the VLM, memory-guarded, via backend/vlm.py)
# ---------------------------------------------------------------------------


def _mock_stage_pause() -> None:
    """A small artificial pause so a MOCK sandbox ingest shows progress
    advancing through captioning/transcription (no-op in real mode / when
    the delay is 0 -- the pytest default). Read dynamically so the
    acceptance script can dial it up."""
    delay = getattr(config, "KB_MOCK_INGEST_STAGE_DELAY_S", 0.0)
    if delay > 0 and config.component_mode("vlm") != "real":
        import time

        time.sleep(delay)


def caption_image_bytes(data: bytes, mime: str, *, prompt: Optional[str] = None) -> str:
    """Caption one image with the VLM. The memory guard (downscale, image
    cap) runs inside `client.chat`. Mock mode returns a deterministic
    caption; real mode routes the actual pixels through llama-server."""
    prompt = config.KB_CAPTION_PROMPT if prompt is None else prompt
    data_url = vlm.image_bytes_to_data_url(data, mime)
    message = vlm.make_image_message(prompt, data_url)
    client = vlm.get_client()
    caption = _run_async(
        client.chat([message], max_tokens=config.KB_CAPTION_MAX_TOKENS, max_images=1)
    )
    _mock_stage_pause()
    return (caption or "").strip()


# ---------------------------------------------------------------------------
# Transcription (faster-whisper, via the Model Manager)
# ---------------------------------------------------------------------------


@dataclass
class TranscriptSegment:
    """One timestamped transcript span (seconds)."""

    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    """A full transcription: every timestamped segment plus the language
    that was used. `language` is either the caller's hint (pinned verbatim)
    or whisper's own auto-detection; `language_probability` is whisper's
    confidence in ITS detection (1.0 when a hint pinned the language -- there
    is nothing to detect). Introduced for Task 5.3 (Audio Studio Transcribe,
    `backend/products/audio_studio/stt.py`) alongside the KB's own Task-0.10
    ingestion, which only ever reads `.segments` (it never needs language)."""

    segments: List[TranscriptSegment]
    language: str
    language_probability: float = 1.0
    # The running text. Not always the segments joined with spaces: one that was cut in
    # two for the subtitles gets no space there (Chinese and Japanese have none).
    text: str = ""


# A small, deterministic language cycle the MOCK transcriber "auto-detects"
# into when no hint is given -- proves the auto-detection PLUMBING (two
# different (fake) clips can detect as two different languages) without any
# real audio analysis. Independent of Audio Studio's XTTS language set on
# purpose (this module must not depend on a downstream product's config).
_MOCK_LANGUAGE_CYCLE: Tuple[str, ...] = (
    "en", "es", "fr", "de", "ru", "zh", "ja", "pt", "it", "ko",
)


def _mock_detect_language(path: Path) -> str:
    """A stable, content-derived "detection" for the mock: hashes a bounded
    prefix of the file's bytes (+ its size) so the SAME clip always detects
    the same way, and a differently-sized/shaped clip can detect
    differently -- exactly the property a real detector has, without
    decoding any audio."""
    try:
        with open(path, "rb") as fh:
            prefix = fh.read(65536)
        size = Path(path).stat().st_size
    except OSError:
        prefix, size = b"", 0
    digest = hashlib.sha1(prefix + str(size).encode("ascii")).hexdigest()
    return _MOCK_LANGUAGE_CYCLE[int(digest, 16) % len(_MOCK_LANGUAGE_CYCLE)]


class MockTranscriber:
    """Sandbox behavior mock (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): no
    audio decoding. Fabricates deterministic timestamped segments derived
    from the file's probed-or-estimated duration and its name, so the
    timecode plumbing (indexing segments with `{start, end}`) runs for
    real. NOT real speech -- real transcription is deferred to Phase 8."""

    name = "mock-whisper"

    def load(self) -> None:
        log.info("[mock whisper] loaded (no real model in mock mode)")

    def unload(self) -> None:
        log.info("[mock whisper] unloaded")

    def transcribe(
        self,
        path: Path,
        *,
        language: Optional[str] = None,
        on_segment: Optional[Callable[[TranscriptSegment], None]] = None,
    ) -> TranscriptionResult:
        """`language` pins the output (no detection needed); omitted/None
        auto-detects via `_mock_detect_language`. `on_segment` (optional) is
        called once per fabricated segment, in order -- Task 5.3's
        `stt.render()` uses it to report incremental progress on a long
        file; the KB's own ingestors (Task 0.10) omit it."""
        _mock_stage_pause()
        duration = probe_duration(path)
        seg_len = max(0.5, config.KB_MOCK_SEGMENT_S)
        count = max(1, int(math.ceil(duration / seg_len)))
        stem = Path(path).stem
        detected = language or _mock_detect_language(path)
        segments: List[TranscriptSegment] = []
        for i in range(count):
            start = round(i * seg_len, 2)
            end = round(min((i + 1) * seg_len, duration), 2)
            segment = TranscriptSegment(
                start=start, end=end,
                text=(
                    f"[mock transcript] segment {i + 1} of '{stem}' "
                    f"({start:.1f}s-{end:.1f}s). Run with "
                    f"EXECUTION_MODE='real' for real faster-whisper output."
                ),
            )
            segments.append(segment)
            if on_segment is not None:
                on_segment(segment)
        log.info("[mock whisper] '%s' -> %d segment(s) over %.1fs (language=%s%s)",
                 Path(path).name, len(segments), duration, detected,
                 "" if language else " auto-detected")
        return TranscriptionResult(
            segments=segments, language=detected,
            language_probability=1.0 if language else 0.9,
        )


def has_sound(path: Path) -> bool:
    """False only for a file that opens and has no sound track, such as a screen
    recording. A file that can't be opened counts as having one: the transcriber then
    says what is wrong with it."""
    try:
        import av

        with av.open(str(path)) as media:
            return len(media.streams.audio) > 0
    except Exception:  # noqa: BLE001 - no PyAV, or not a media file
        return True


# What the model is shown before every 30 seconds (KI-183). It writes on in the same style,
# with capitals, commas and full stops; nobody is likely to say exactly this. Not in Chinese:
# there it brought repeats, invented credits and long parts (KI-236, the owner's answer to AA).
_STYLE = {
    "en": "On Monday, Anna opened the window. Was it raining? No, the street was dry, and the sun was out.",
    "es": "El lunes, Ana abrió la ventana. ¿Llovía? No, la calle estaba seca, y hacía sol.",
    "fr": "Lundi, Anne a ouvert la fenêtre. Est-ce qu'il pleuvait ? Non, la rue était sèche, et il faisait beau.",
    "de": "Am Montag öffnete Anna das Fenster. Regnete es? Nein, die Straße war trocken, und die Sonne schien.",
    "ru": "В понедельник Анна открыла окно. Шёл дождь? Нет, улица была сухой, и светило солнце.",
    "ja": "月曜日、アンナは窓を開けました。雨でしたか？いいえ、道は乾いていて、日が出ていました。",
}

_SENTENCE_ENDS = tuple(".!?…。！？")
_CLAUSE_ENDS = tuple(",;:，、；：")
_PAUSE_S, _LONG_PAUSE_S = 0.3, 1.0
_SHORTEST_PART_S = 1.0
_AROUND_S = 0.3  # read again with a part, so that no word of it is cut


def _letters(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _repeats(text: str, shown: str) -> bool:
    """True if `text` is nothing but (a good piece of) the sentence the model was shown."""
    said, sentence = _letters(text), _letters(shown)
    return bool(sentence) and (sentence in said and len(said) < 1.3 * len(sentence)
                               or len(said) * 3 >= len(sentence) and said in sentence)


_TOKEN_RE = re.compile(r"[぀-ヿ㐀-鿿]|[^\W_぀-ヿ㐀-鿿]+(?:['’][^\W_]+)*")


def _tokens(text: str) -> List[Tuple[str, int]]:
    """The words of `text`, in small letters, each with where it starts; in Chinese and
    Japanese, which have no spaces, its characters."""
    return [(m.group().casefold(), m.start()) for m in _TOKEN_RE.finditer(text)]


def _blocks(said: Sequence[str], other: Sequence[str]) -> list:
    """The runs of `said` that also stand in `other`, in order: `a` and `b` are where they
    begin in the two, `size` is how many words they have."""
    return SequenceMatcher(None, said, other, autojunk=False).get_matching_blocks()[:-1]


def _shown_tail(text: str, shown: str) -> Optional[int]:
    """Where in `text` an ending begins that seems to be made from the sentence the model was
    shown, or None (KI-236). Not only an exact piece of it: at the cut-off end of a Japanese
    reading, "自分たち" was followed by "が窓を開けました", and the sentence has
    "は窓を開けました". What was really said before it is kept."""
    body = text.rstrip("".join(_SENTENCE_ENDS) + "\"'”’»」) ")
    start = max((body.rfind(mark) + 1 for mark in _SENTENCE_ENDS), default=0)
    said = _tokens(body[start:])
    words = [word for word, _ in said]
    blocks = _blocks(words, [word for word, _ in _tokens(shown)])
    if not blocks or len(words) - (blocks[-1].a + blocks[-1].size) > 1:
        return None  # the last words are not from it
    run = blocks[-1]
    first, same = run.a, words[run.a:run.a + run.size]
    for before in reversed(blocks[:-1]):  # one other word between them: the same phrase
        if run.a - (before.a + before.size) > 1 or run.b - (before.b + before.size) > 1:
            break
        run, first, same = before, before.a, words[before.a:before.a + before.size] + same
    if _TOKEN_RE.match(body[-1:]) and len(words[-1]) == 1 and not words[-1].isascii():
        enough = len(same) >= 5 and any(not "ぁ" <= c <= "ゖ" for c in same)  # more than "ていました"
    else:
        enough = len("".join(same)) >= 6 and (len(same) >= 3 or first == 0)
    if not enough:
        return None
    at = start + said[first][1]
    # With what opens a sentence: "¿", a dash, a quotation mark.
    return len(text[:at].rstrip("¿¡—–-«“\"'「 ")) if first == 0 else at


def _was_said(piece: str, heard: str) -> bool:
    """Whether at least half of `piece` stands in `heard` too."""
    words = [word for word, _ in _tokens(piece)]
    blocks = _blocks(words, [word for word, _ in _tokens(heard)])
    return 2 * sum(block.size for block in blocks if block.size > 1 or len(words) == 1) >= len(words)


def _up_to(words: list, letters: int) -> list:
    """The first of whisper's `words`, as many as hold `letters` letters."""
    kept = []
    for word in words:
        letters -= len(_letters(word.word))
        if letters < 0:
            break
        kept.append(word)
    return kept


def _short_parts(words: list, limit_s: float) -> List[list]:
    """`words` in parts of at most `limit_s` seconds, cut where a reader would: after a
    sentence or at a long pause, else after a comma, else at a pause, and as near to the
    middle as possible."""
    length = words[-1].end - words[0].start
    if length <= limit_s or len(words) < 2:
        return [words]

    def worth(i: int) -> float:
        before, after = words[i - 1], words[i]
        left, right = before.end - words[0].start, words[-1].end - after.start
        said, pause = before.word.rstrip("\"'”’») "), after.start - before.end
        kind = (3 if said.endswith(_SENTENCE_ENDS) or pause >= _LONG_PAUSE_S
                else 2 if said.endswith(_CLAUSE_ENDS) else 1 if pause >= _PAUSE_S else 0)
        if min(left, right) < _SHORTEST_PART_S:
            kind = -1
        return kind - abs(left - right) / length

    cut = max(range(1, len(words)), key=worth)
    return _short_parts(words[:cut], limit_s) + _short_parts(words[cut:], limit_s)


class WhisperTranscriber:
    """REAL faster-whisper (Systran/faster-whisper-large-v3). Loaded lazily
    from the shared HF cache offline -- NEVER downloaded at runtime. Decodes
    audio from any container (mp3/wav/mp4/...) via its bundled PyAV, so a
    video's audio track transcribes with no separate extraction step.
    Driven through the Model Manager as the in-process `stt` model."""

    name = "faster-whisper-large-v3"

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:  # pragma: no cover - real path (Phase 8)
        with self._lock:
            if self._model is not None:
                return
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise IngestError(
                    "faster-whisper is not installed -- cannot transcribe. "
                    "Install requirements.txt on the target machine; run in "
                    "EXECUTION_MODE='mock' in the sandbox."
                ) from exc
            device = config.KB_WHISPER_DEVICE
            compute = config.KB_WHISPER_COMPUTE_TYPE
            log.info("loading faster-whisper '%s' (device=%s, compute=%s) "
                     "from the offline HF cache", config.KB_WHISPER_MODEL,
                     device, compute)
            try:
                self._model = WhisperModel(
                    config.KB_WHISPER_MODEL, device=device, compute_type=compute,
                )
            except Exception as exc:
                raise IngestError(
                    f"could not load faster-whisper '{config.KB_WHISPER_MODEL}' "
                    f"({exc}). No download is attempted (this machine may be "
                    f"offline). Run scripts/download_all.py on the DEV machine "
                    f"(Task 0.12) to populate the shared HF_HOME cache."
                ) from exc

    def unload(self) -> None:  # pragma: no cover - real path (Phase 8)
        with self._lock:
            self._model = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best-effort VRAM release
            pass
        log.info("faster-whisper unloaded")

    def transcribe(
        self,
        path: Path,
        *,
        language: Optional[str] = None,
        on_segment: Optional[Callable[[TranscriptSegment], None]] = None,
    ) -> TranscriptionResult:
        """`language` (e.g. "es") pins faster-whisper's own language
        detection; omitted/None auto-detects (`info.language` /
        `info.language_probability`, per faster-whisper's documented
        `WhisperModel.transcribe` API). `on_segment` (optional) is called
        once per segment as whisper's segment GENERATOR yields it, so a
        caller can report real incremental progress on a long file."""
        if not has_sound(path):
            # KI-204: whisper's decoder fails on these ("tuple index out of range").
            log.info("'%s' has no sound track -- nothing to transcribe", Path(path).name)
            return TranscriptionResult(segments=[], language=language or "",
                                       language_probability=0.0)
        self.load()
        limit_s = config.KB_WHISPER_MAX_PART_S
        options = dict(
            word_timestamps=limit_s > 0,
            vad_filter=config.KB_WHISPER_SKIP_SILENCE,
            condition_on_previous_text=config.KB_WHISPER_CARRY_TEXT,
        )
        segments, info = self._model.transcribe(str(path), language=language, **options)
        shown = ""
        if config.KB_WHISPER_PUNCTUATION:
            shown = _STYLE.get(language or getattr(info, "language", None) or "", "")
        if shown:
            # The first call has only found the language: the text is made while it is read.
            # `hotwords` is the one thing faster-whisper shows the model every 30 seconds.
            segments, _ = self._model.transcribe(
                str(path), language=language or info.language, hotwords=shown, **options)
        length_s = float(getattr(info, "duration", 0.0) or 0.0)
        out: List[TranscriptSegment] = []
        whole: List[str] = []
        really_said: List[object] = []  # parts that are words of the example and were heard again

        def said() -> Iterator[Tuple[object, str]]:
            for seg in segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                if length_s and float(seg.start) >= length_s - 0.1:
                    continue  # after the end of the recording: nobody said that
                if _repeats(text, shown):
                    if not self._was_spoken(path, seg, text, language or info.language):
                        continue
                    really_said.append(seg)
                yield seg, text

        for seg, text, last in _with_last(said()):
            words = list(getattr(seg, "words", None) or [])
            if last and shown and seg not in really_said:
                kept = self._without_the_example(path, seg, text, shown, language or info.language)
                words, text = _up_to(words, len(_letters(kept))), kept
                if not text:
                    continue
            whole.append(text)
            parts = [(seg.start, seg.end, text)]
            if words and limit_s > 0:
                parts = [(part[0].start, part[-1].end, "".join(w.word for w in part).strip())
                         for part in _short_parts(words, limit_s)]
            for start, end, said in parts:
                if said:
                    out.append(TranscriptSegment(start=round(float(start), 2),
                                                 end=round(float(end), 2), text=said))
                    if on_segment is not None:
                        on_segment(out[-1])
        # Without speech, the language whisper "detects" means nothing.
        detected = language or (getattr(info, "language", None) or "en" if out else "")
        probability = (
            1.0 if language
            else float(getattr(info, "language_probability", 1.0) or 1.0)
        )
        log.info("faster-whisper '%s' -> %d segment(s) (language=%s%s)",
                 Path(path).name, len(out), detected, "" if language else " auto-detected")
        return TranscriptionResult(
            segments=out, language=detected, language_probability=probability,
            text=" ".join(whole),
        )

    def _heard_again(self, path: Path, language: str, *clip: float) -> str:
        """What the model hears from `clip` (start, end) on, without the example sentence."""
        again, _ = self._model.transcribe(str(path), language=language, clip_timestamps=list(clip))
        return " ".join(part.text or "" for part in again)

    def _was_spoken(self, path: Path, seg, text: str, language: str) -> bool:
        """Whether somebody said this part, which is nothing but words of the example sentence.
        Nearly always the model took it from there; but "the street was dry, and the sun was
        out" is also a thing people say (KI-252). So the recording is asked, as for an ending."""
        log.info("reading %.1f to %.1f s of '%s' once more, without the example sentence",
                 float(seg.start), float(seg.end), Path(path).name)
        heard = self._heard_again(path, language, max(0.0, float(seg.start) - _AROUND_S), float(seg.end) + _AROUND_S)
        spoken = _was_said(text, heard)
        log.info("that part of '%s' was %s", Path(path).name,
                 "really said" if spoken else "the example sentence: left out")
        return spoken

    def _without_the_example(self, path: Path, seg, text: str, shown: str, language: str) -> str:
        """The last part of a recording without what the model added from the sentence it was
        shown (KI-236). Such an ending is only suspected from its words; whether somebody said
        it is asked of the recording: that part is read once more, without the sentence."""
        heard = None
        while True:
            at = _shown_tail(text, shown)
            if at is None:
                return text
            if heard is None:
                log.info("reading the end of '%s' once more, without the example sentence", Path(path).name)
                heard = self._heard_again(path, language, float(seg.start))
            if _was_said(text[at:], heard):
                return text
            log.info("the end of '%s' was made up from the example sentence: %d characters left out",
                     Path(path).name, len(text) - at)
            text = text[:at].rstrip()


def _with_last(items: Iterator[Tuple[object, str]]) -> Iterator[Tuple[object, str, bool]]:
    """`items`, each with whether it is the last one: one is held back until the next comes."""
    held = None
    for item in items:
        if held is not None:
            yield *held, False
        held = item
    if held is not None:
        yield *held, True


_transcriber = None
_transcriber_guard = threading.Lock()


def build_transcriber():
    """Pick the transcriber for the current `whisper` component mode:
    real faster-whisper on hardware, deterministic mock in the sandbox."""
    if config.component_mode("whisper") == "real":
        log.info("KB transcription: REAL faster-whisper")
        return WhisperTranscriber()
    log.info("KB transcription: MOCK (deterministic timestamped segments)")
    return MockTranscriber()


def get_transcriber():
    """The app-wide transcriber singleton (rebuilt via `reset_transcriber`)."""
    global _transcriber
    with _transcriber_guard:
        if _transcriber is None:
            _transcriber = build_transcriber()
        return _transcriber


def reset_transcriber() -> None:
    global _transcriber
    with _transcriber_guard:
        _transcriber = None


# ---------------------------------------------------------------------------
# Media probing + keyframe extraction (OpenCV/ffmpeg, synthetic fallback)
# ---------------------------------------------------------------------------


def probe_duration(path: Path) -> float:
    """Best-effort media duration in seconds.

    WAV is read exactly with the stdlib `wave` module (no dependency). For
    other containers, OpenCV or ffprobe are tried when available; failing
    all that, a configured fallback is used so the mock pipeline still
    produces a plausible number of segments/keyframes in the sandbox.
    """
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                rate = w.getframerate() or 1
                return max(0.1, w.getnframes() / float(rate))
        except (wave.Error, OSError):
            pass
    # OpenCV frame_count / fps
    try:
        import cv2

        cap = cv2.VideoCapture(str(p))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            if fps > 0 and frames > 0:
                return max(0.1, frames / fps)
        finally:
            cap.release()
    except Exception:  # noqa: BLE001 - no cv2 / undecodable -> try ffprobe
        pass
    # ffprobe
    import shutil
    import subprocess

    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
                capture_output=True, text=True, timeout=config.FFMPEG_FRAME_TIMEOUT_S,
            )
            return max(0.1, float(out.stdout.strip()))
        except (ValueError, OSError, subprocess.TimeoutExpired):
            pass
    return config.KB_MOCK_MEDIA_DURATION_S


def keyframe_timecodes(duration: float, interval_s: float, max_frames: int) -> List[float]:
    """Timecodes (seconds) for one keyframe every `interval_s`, capped at
    `max_frames`, always sampling the midpoint of each slice so a frame
    stays strictly inside the clip. Evenly spaced across the whole duration
    when the interval would exceed the cap."""
    duration = max(0.1, float(duration))
    interval_s = max(0.1, float(interval_s))
    max_frames = max(1, int(max_frames))
    count = max(1, min(max_frames, int(math.ceil(duration / interval_s))))
    if count == 1:
        return [round(duration / 2.0, 2)]
    step = duration / count
    return [round(step * (i + 0.5), 2) for i in range(count)]


def extract_keyframes(
    path: Path,
    *,
    interval_s: Optional[float] = None,
    max_frames: Optional[int] = None,
    max_long_edge: Optional[int] = None,
) -> List[Tuple[float, bytes]]:
    """Return `(timecode_seconds, jpeg_bytes)` for each sampled keyframe.

    Tries a real decoder first -- OpenCV, then the ffmpeg CLI -- and falls
    back to deterministic SYNTHETIC frames (labelled placeholder images)
    when no decoder is available or the file cannot be decoded (the
    sandbox has neither OpenCV nor ffmpeg). Real keyframe decode from a
    real video is deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md).
    """
    p = Path(path)
    interval_s = config.KB_VIDEO_KEYFRAME_INTERVAL_S if interval_s is None else interval_s
    max_frames = config.KB_VIDEO_MAX_KEYFRAMES if max_frames is None else max_frames

    frames = _extract_keyframes_cv2(p, interval_s, max_frames, max_long_edge)
    if frames is None:
        frames = _extract_keyframes_ffmpeg(p, interval_s, max_frames, max_long_edge)
    if frames is None:
        log.info("no video decoder (OpenCV/ffmpeg) available or decode failed "
                 "for '%s' -- synthesizing deterministic keyframes (sandbox)",
                 p.name)
        frames = _synth_keyframes(p, interval_s, max_frames)
    return frames


def _downscale_jpeg(data: bytes, max_long_edge: Optional[int]) -> bytes:
    """Downscale to the guard's long edge and re-encode JPEG (keyframes are
    opaque). Reuses the VLM memory-guard downscaler for one source of truth."""
    small, _mime = vlm.downscale_image_bytes(data, max_long_edge=max_long_edge)
    return small


def _extract_keyframes_cv2(
    path: Path, interval_s: float, max_frames: int, max_long_edge,
) -> Optional[List[Tuple[float, bytes]]]:
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps <= 0 or total <= 0:
            return None
        duration = total / fps
        frames: List[Tuple[float, bytes]] = []
        for t in keyframe_timecodes(duration, interval_s, max_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, t * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            frames.append((t, _downscale_jpeg(encoded.tobytes(), max_long_edge)))
        return frames or None
    except Exception:  # noqa: BLE001 - undecodable -> caller falls back
        log.debug("OpenCV keyframe decode failed for %s", path, exc_info=True)
        return None
    finally:
        cap.release()


def _extract_keyframes_ffmpeg(
    path: Path, interval_s: float, max_frames: int, max_long_edge,
) -> Optional[List[Tuple[float, bytes]]]:
    import shutil
    import subprocess
    import tempfile

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return None
    duration = probe_duration(path)
    frames: List[Tuple[float, bytes]] = []
    with tempfile.TemporaryDirectory(prefix="offline_ai_kb_kf_") as tmp:
        for i, t in enumerate(keyframe_timecodes(duration, interval_s, max_frames)):
            out = Path(tmp) / f"kf_{i:03d}.jpg"
            job_context.check_cancelled()
            try:
                result = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
                     "-frames:v", "1", "-y", str(out)],
                    capture_output=True, text=True, timeout=config.FFMPEG_FRAME_TIMEOUT_S,
                )
            except subprocess.TimeoutExpired:
                # Stuck on this one, so it would be on the next: keep what there is.
                log.warning("ffmpeg got stuck on a keyframe of %s: kept %d", path.name, len(frames))
                break
            if result.returncode == 0 and out.is_file():
                frames.append((t, _downscale_jpeg(out.read_bytes(), max_long_edge)))
    return frames or None


def _synth_keyframes(
    path: Path, interval_s: float, max_frames: int,
) -> List[Tuple[float, bytes]]:
    """Deterministic placeholder keyframes for the sandbox: one labelled
    solid-colour image per timecode. The pipeline (caption -> index ->
    store -> resolve_media) runs end-to-end without a real decoder."""
    from PIL import Image, ImageDraw

    duration = probe_duration(path)
    frames: List[Tuple[float, bytes]] = []
    palette = [(200, 60, 60), (60, 120, 200), (60, 170, 90), (210, 160, 40)]
    for i, t in enumerate(keyframe_timecodes(duration, interval_s, max_frames)):
        colour = palette[i % len(palette)]
        img = Image.new("RGB", (640, 360), colour)
        draw = ImageDraw.Draw(img)
        draw.text((20, 20), f"{Path(path).name}\nkeyframe {i + 1} @ {t:.1f}s",
                  fill="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        frames.append((t, buf.getvalue()))
    return frames


# ---------------------------------------------------------------------------
# The ingestors (registered behind kb_service's pluggable interface)
# ---------------------------------------------------------------------------
# Each implements the Task 0.9 `Ingestor` protocol -- `supports()` +
# `ingest(*, doc_id, path, filename) -> IngestResult` -- unchanged, so no
# interface churn. They report fine-grained progress through the shared
# registry (keyed by the doc_id they are handed) and write derived media
# (video keyframes) next to the original inside store/originals/<doc_id>/.


def _document_chunks(text: str, *, page: Optional[int] = None) -> List[Chunk]:
    """Chunk a block of document text at ~500 tokens with overlap, tagging
    each chunk with its page number when known (PDF)."""
    from backend.knowledge_base import kb_service

    metadata = {"page": page} if page is not None else {}
    return [
        Chunk(text=piece, media_type="text", metadata=dict(metadata))
        for piece in kb_service.chunk_document_text(text)
    ]


def _extract_pdf_pages(path: Path) -> List[str]:
    """Text per page. pdfplumber first (better layout), pypdf fallback."""
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            pages = [(pg.extract_text() or "") for pg in pdf.pages]
        if any(t.strip() for t in pages):
            return pages
    except Exception:  # noqa: BLE001 - fall back to pypdf
        log.debug("pdfplumber failed on %s; trying pypdf", path, exc_info=True)
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(pg.extract_text() or "") for pg in reader.pages]


class PdfIngestor:
    """Documents: PDF -> per-page text -> ~500-token chunks, page in metadata."""

    name = "pdf"
    extensions: Tuple[str, ...] = (".pdf",)
    media_type = "document"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str):
        from backend.knowledge_base.kb_service import IngestResult

        prog = get_progress()
        prog.update(doc_id, state=STATE_PROCESSING, stage="parsing PDF", progress=0.1)
        pages = _extract_pdf_pages(path)
        chunks: List[Chunk] = []
        for page_no, page_text in enumerate(pages, start=1):
            if page_text.strip():
                chunks.extend(_document_chunks(page_text, page=page_no))
        prog.update(doc_id, stage="parsed", progress=0.9,
                    detail=f"{len(pages)} page(s)")
        return IngestResult(chunks=chunks, media_type=self.media_type)


class DocxIngestor:
    """Documents: DOCX -> paragraphs + table cells -> ~500-token chunks."""

    name = "docx"
    extensions: Tuple[str, ...] = (".docx",)
    media_type = "document"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str):
        from backend.knowledge_base.kb_service import IngestResult
        import docx

        prog = get_progress()
        prog.update(doc_id, state=STATE_PROCESSING, stage="parsing DOCX", progress=0.1)
        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n\n".join(parts)
        chunks = _document_chunks(text)
        prog.update(doc_id, stage="parsed", progress=0.9)
        return IngestResult(chunks=chunks, media_type=self.media_type)


class ImageIngestor:
    """Images -> VLM caption indexed, original stored (resolve_media points
    answer-time queries back at the actual pixels)."""

    name = "image"
    extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
    media_type = "image"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str):
        from backend.knowledge_base.kb_service import IngestResult

        prog = get_progress()
        prog.update(doc_id, state=STATE_PROCESSING, stage="loading VLM", progress=0.1)
        acquire_models([config.KB_VLM_KEY])
        prog.update(doc_id, stage="captioning image", progress=0.3)
        data = path.read_bytes()
        caption = caption_image_bytes(data, _image_mime(data))
        chunk = Chunk(
            text=caption, media_type="image",
            metadata={"caption": caption, "source_filename": filename},
        )
        prog.update(doc_id, stage="captioned", progress=0.9,
                    detail=caption[:80])
        return IngestResult(chunks=[chunk], media_type=self.media_type)


# Shown beside a document in the Knowledge Base's list (KI-183).
NO_SPEECH_AUDIO = "No speech was found in this recording, so it can't be searched."
NO_SPEECH_VIDEO = "No speech was found in this video. Its pictures can be searched."


def _transcribe(path: Path) -> List[TranscriptSegment]:
    """The whole transcript; a stopped job ends at the next segment (KI-034)."""
    return get_transcriber().transcribe(
        path, on_segment=lambda _segment: job_context.check_cancelled()
    ).segments


class VideoIngestor:
    """Video -> keyframes (captioned) + audio transcript (whisper), each
    indexed with its timecode. Keyframe images are stored next to the
    original so resolve_media can hand the VLM the exact retrieved frame."""

    name = "video"
    extensions: Tuple[str, ...] = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
    media_type = "video"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str):
        from backend.knowledge_base.kb_service import IngestResult

        prog = get_progress()
        prog.update(doc_id, state=STATE_PROCESSING, stage="loading models",
                    progress=0.05)
        acquire_models([config.KB_VLM_KEY, config.KB_STT_KEY])

        # (1) keyframes -> caption each, storing the frame image on disk.
        prog.update(doc_id, stage="extracting keyframes", progress=0.15)
        keyframes = extract_keyframes(path)
        frames_dir = path.parent / "keyframes"
        # No parents=True: if the doc was deleted (or the KB cleared) while
        # this ran, fail here rather than recreate its folder (KI-030).
        frames_dir.mkdir(exist_ok=True)
        originals_name = config.KB_ORIGINALS_DIR.name
        chunks: List[Chunk] = []
        n = len(keyframes) or 1
        for i, (timecode, jpeg) in enumerate(keyframes):
            job_context.check_cancelled()  # stopped: don't caption the rest
            frame_name = f"frame_{i:04d}_{timecode:.2f}s.jpg"
            (frames_dir / frame_name).write_bytes(jpeg)
            frame_rel = f"{originals_name}/{doc_id}/keyframes/{frame_name}"
            prog.update(doc_id, stage="captioning keyframes",
                        progress=0.15 + 0.45 * (i / n),
                        detail=f"frame {i + 1}/{len(keyframes)} @ {timecode:.1f}s")
            caption = caption_image_bytes(jpeg, "image/jpeg")
            chunks.append(Chunk(
                text=f"[keyframe @ {timecode:.1f}s] {caption}",
                media_type="video_keyframe",
                metadata={
                    "timecode": timecode,
                    "frame_path": frame_rel,
                    "frame_index": i,
                    "caption": caption,
                },
            ))

        # (2) audio track -> whisper transcript (timestamped segments).
        prog.update(doc_id, stage="transcribing audio", progress=0.65, detail="")
        spoken = _transcribe(path)
        for seg in spoken:
            chunks.append(Chunk(
                text=seg.text, media_type="audio_segment",
                metadata={"start": seg.start, "end": seg.end},
            ))
        prog.update(doc_id, stage="transcribed", progress=0.92,
                    detail=f"{len(keyframes)} keyframe(s)")
        return IngestResult(chunks=chunks, media_type=self.media_type,
                            note="" if spoken else NO_SPEECH_VIDEO)


class AudioIngestor:
    """Audio (mp3/wav/...) -> whisper transcript, timestamped segments indexed."""

    name = "audio"
    extensions: Tuple[str, ...] = (".mp3", ".wav", ".m4a", ".ogg", ".oga", ".flac")
    media_type = "audio"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str):
        from backend.knowledge_base.kb_service import IngestResult

        prog = get_progress()
        prog.update(doc_id, state=STATE_PROCESSING, stage="loading whisper",
                    progress=0.1)
        acquire_models([config.KB_STT_KEY])
        prog.update(doc_id, stage="transcribing audio", progress=0.3)
        chunks: List[Chunk] = []
        for seg in _transcribe(path):
            chunks.append(Chunk(
                text=seg.text, media_type="audio_segment",
                metadata={"start": seg.start, "end": seg.end},
            ))
        prog.update(doc_id, stage="transcribed", progress=0.9,
                    detail=f"{len(chunks)} segment(s)")
        return IngestResult(chunks=chunks, media_type=self.media_type,
                            note="" if chunks else NO_SPEECH_AUDIO)


# The multi-modal ingestors Task 0.10 plugs into kb_service's registry.
_MEDIA_INGESTORS = (
    PdfIngestor(), DocxIngestor(), ImageIngestor(), VideoIngestor(), AudioIngestor(),
)
_register_lock = threading.Lock()


def register_all() -> None:
    """Register every Task 0.10 ingestor with `kb_service.INGESTORS` (behind
    the pluggable interface). Idempotent -- an ingestor already present (by
    name) is not added twice, so this is safe to call on every upload."""
    from backend.knowledge_base import kb_service

    with _register_lock:
        present = {getattr(i, "name", None) for i in kb_service.INGESTORS}
        for ingestor in _MEDIA_INGESTORS:
            if ingestor.name not in present:
                kb_service.register_ingestor(ingestor)
                present.add(ingestor.name)


# ---------------------------------------------------------------------------
# Answer-time media resolution
# ---------------------------------------------------------------------------


def resolve_media(hits: Sequence[dict], *, store_dir: Optional[Path] = None) -> List[dict]:
    """Attach the ORIGINAL file path to image / video-keyframe query hits.

    For an image hit, the pixels are the stored original; for a video
    keyframe, they are the stored frame image (`metadata['frame_path']`); for
    a ColQwen visual-PDF page hit (Task 0.13), they are the stored rendered
    page image (`metadata['page_path']`). Each applicable hit gains an
    absolute `media_path` (validated inside the store via
    `file_server.safe_resolve`) the caller reads + base64s into the VLM prompt
    so the answer is grounded on the actual pixels (01_PROJECT_DESIGN.md §8.2).
    Non-visual hits pass through unchanged.
    """
    store = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
    resolved: List[dict] = []
    for hit in hits:
        out = dict(hit)
        media_type = out.get("media_type")
        rel: Optional[str] = None
        if media_type == "image":
            rel = out.get("source_file")
        elif media_type == "video_keyframe":
            rel = (out.get("metadata") or {}).get("frame_path")
        elif media_type == "pdf_page":
            rel = (out.get("metadata") or {}).get("page_path")
        if rel:
            try:
                path = file_server.safe_resolve(store, rel)
                if path.is_file():
                    out["media_path"] = str(path)
            except file_server.PathTraversalError:
                log.warning("resolve_media: refused out-of-store path %r", rel)
        resolved.append(out)
    return resolved
