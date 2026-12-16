"""stt.py -- faster-whisper large-v3 transcription (Task 5.3).

`01_PROJECT_DESIGN.md` §5.2 ("transcription") / §5.3 ("Transcription:
faster-whisper large-v3"). This module is the Audio Studio-facing surface
over the whisper integration Task 0.10 already built for the Knowledge Base
(`backend/knowledge_base/ingest.py`): the SAME `stt` MODEL_TABLE key, the
SAME `ingest.get_transcriber()` singleton (mock or real, chosen by
`component_mode("whisper")`), and the SAME `ingest.register_whisper_with_manager()`
registration -- **no second loader/unloader pair is created here**. What
this module adds is:

  * acquiring `stt` under AUDIO STUDIO's own product id (so the Model
    Manager's one-product-at-a-time rule and the idle-unload policy treat
    Transcribe like any other Audio Studio engine -- exactly `tts.py`'s
    `acquire_engine()` sibling);
  * an optional language HINT alongside auto-detection (KB ingestion never
    needed either -- it just wants segments);
  * assembling the full transcript text + ready-to-download `.srt`/`.txt`
    strings from the timestamped segments;
  * the clean internal API Atelier imports in Phase 6:

        transcribe(path, language=None) -> TranscriptResult

    (Language Teacher's speaking practice pins the target language; Acting
    Coach's scene-line advancement and pacing metrics read `.segments`.)

**Video uploads.** `01_PROJECT_DESIGN.md` §5.2 "video -- extract audio
track": faster-whisper decodes the audio track directly from any container
(mp4/webm/mov/...) via its bundled PyAV, so there is no separate extraction
step in the REAL path -- the whole file is simply handed to
`WhisperModel.transcribe()`. In the sandbox MOCK path, `ingest.probe_duration()`
already falls back to OpenCV/ffprobe/a configured default for a video file,
so the timestamp plumbing runs the same way regardless of whether the
upload was audio or video (`backend/products/audio_studio/service.py` is
what actually widens the accepted upload mime to `video/...`, via
`audio_io.data_url_to_media_bytes`).

**Mock / real split** (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): entirely
inherited from `ingest.py` -- this module never imports `faster_whisper`
itself and has no mock/real branching of its own; `backend=` on the result
just reports which one ran (from `component_mode("whisper")`), matching
`tts.SynthResult.backend`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from backend import config, job_context, model_manager
from backend.knowledge_base import ingest as kb_ingest

log = logging.getLogger("offline_ai.audio_studio.stt")

# A transcription progress callback: (fraction 0..1, phase label) -- mirrors
# `tts.ProgressCb`.
ProgressCb = Callable[[float, str], None]

# The ONE shared MODEL_TABLE key/model instance (Task 0.10's whisper); reused
# verbatim, never duplicated.
STT_KEY: str = config.KB_STT_KEY


class STTError(RuntimeError):
    """Base class for everything this module raises (wraps
    `kb_ingest.IngestError` so callers of THIS module -- the Audio Studio
    service layer, Atelier in Phase 6 -- never need to know the transcript
    plumbing lives in `backend.knowledge_base`)."""


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# Result shapes
# ---------------------------------------------------------------------------


@dataclass
class TranscriptSegment:
    """One timestamped transcript line, numbered for SRT export and the
    frontend's clickable-segment list."""

    index: int
    start: float
    end: float
    text: str

    def to_public(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "text": self.text,
        }


@dataclass
class TranscriptResult:
    """A full transcription: the assembled text, every timestamped segment,
    the language used (hinted or auto-detected), and the two export formats
    Transcribe's Download buttons offer -- mirrors `tts.SynthResult`."""

    text: str
    language: str
    language_probability: float
    segments: List[TranscriptSegment]
    duration_s: float
    backend: str  # "mock" | "real"
    model: str    # e.g. "faster-whisper-large-v3" | "mock-whisper"
    srt: str
    txt: str

    def to_public(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "language": self.language,
            "segments": [s.to_public() for s in self.segments],
            "srt": self.srt,
            "txt": self.txt,
        }


# ---------------------------------------------------------------------------
# SRT export (pure Python -- runs for real in the sandbox)
# ---------------------------------------------------------------------------


def _srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def segments_to_srt(segments: List[TranscriptSegment]) -> str:
    """Render `segments` as a standard SubRip (.srt) file: a blank-line-
    separated sequence of `<index>\\n<start> --> <end>\\n<text>\\n` blocks
    (RFC-less but universally recognized -- VLC/most video players/editors
    all load this exact shape)."""
    lines: List[str] = []
    for segment in segments:
        lines.append(str(segment.index + 1))
        lines.append(f"{_srt_timestamp(segment.start)} --> {_srt_timestamp(segment.end)}")
        lines.append(segment.text)
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model-Manager acquisition (reuses ingest.py's registration -- no duplicate)
# ---------------------------------------------------------------------------


def acquire(manager=None, product_id: Optional[str] = None) -> dict:
    """Make the shared `stt` model resident for `product_id` (default: Audio
    Studio) through the Model Manager. Registers the SAME whisper
    loader/unloader pair `backend/knowledge_base/ingest.py` (Task 0.10)
    already owns (idempotent -- `register_inprocess` just re-sets the
    callable pair; no second loader is created), SWAPS out whatever OTHER
    Audio Studio engine is resident under this product first (`tts.
    acquire_engine()`'s cross-engine sibling -- every Audio Studio tab shares
    ONE product id, so the ordinary one-product-at-a-time rule alone would not
    catch a Transcribe-after-TTS switch), and then acquires it.

    A DIFFERENT product_id (the Knowledge Base's own ingestion, or Atelier in
    Phase 6) acquiring "stt" triggers the ordinary one-product-at-a-time
    swap -- expected, not a bug: whisper is one shared model instance, used
    by whichever product last acquired it.
    """
    manager = manager or model_manager.get_manager()
    product_id = product_id or config.AUDIO_STUDIO_PRODUCT_ID
    kb_ingest.register_whisper_with_manager(manager)
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings_resident = loaded & (set(config.AUDIO_STUDIO_ENGINE_KEYS) - {STT_KEY})
    if status["active_product"] == product_id and siblings_resident:
        log.info(
            "Audio Studio: swapping engine -- unloading %s before loading "
            "'%s' (load one at a time, §5.3)",
            sorted(siblings_resident), STT_KEY,
        )
        manager.unload_product(product_id)
    try:
        return manager.acquire(product_id, [STT_KEY])
    except kb_ingest.IngestError as exc:
        raise STTError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def render(
    path: Union[str, Path],
    *,
    language: Optional[str] = None,
    on_progress: Optional[ProgressCb] = None,
) -> TranscriptResult:
    """Transcribe `path` with an ALREADY-ACQUIRED whisper (the service
    acquires in its request handler for early failure reporting, then calls
    this from the background job -- mirrors `tts.render()`). `language`
    pins the language; omitted/None auto-detects."""
    progress = on_progress or _noop_progress
    path = Path(path)

    transcriber = kb_ingest.get_transcriber()
    transcriber.load()  # defensive -- acquire() already loaded us
    progress(0.02, "Loading whisper…")

    duration = kb_ingest.probe_duration(path)

    def _on_segment(_seg) -> None:
        job_context.check_cancelled()  # a stopped job ends at the next stretch of speech
        # Progress side-channel only -- the authoritative segment list comes
        # from the returned TranscriptionResult below, not accumulated here.
        if duration > 0:
            progress(
                max(0.05, min(0.95, _seg.end / duration)),
                f"Transcribing… {_seg.end:.1f}s/{duration:.1f}s",
            )

    hint = (language or "").strip().lower() or None
    try:
        result = transcriber.transcribe(path, language=hint, on_segment=_on_segment)
    except kb_ingest.IngestError as exc:
        raise STTError(str(exc)) from exc

    progress(0.97, "Assembling transcript")
    segments = [
        TranscriptSegment(index=i, start=s.start, end=s.end, text=s.text)
        for i, s in enumerate(result.segments)
    ]
    text = (result.text or " ".join(s.text for s in segments)).strip()
    srt = segments_to_srt(segments)
    backend = "real" if config.component_mode("whisper") == "real" else "mock"

    progress(1.0, "Done")
    log.info(
        "[%s %s] transcribed '%s' -> %d segment(s), %.1fs (language=%s%s)",
        backend, transcriber.name, path.name, len(segments), duration,
        result.language or "none", "" if hint else " auto-detected",
    )
    return TranscriptResult(
        text=text,
        language=result.language,
        language_probability=result.language_probability,
        segments=segments,
        duration_s=duration,
        backend=backend,
        model=transcriber.name,
        srt=srt,
        txt=text,
    )


def transcribe(
    path: Union[str, Path],
    *,
    language: Optional[str] = None,
    on_progress: Optional[ProgressCb] = None,
    manager=None,
    product_id: Optional[str] = None,
) -> TranscriptResult:
    """THE clean internal API (Task 5.3 deliverable) -- mirrors
    `tts.synthesize()`. Acquires whisper through the Model Manager (reusing
    the exact Phase-0 registration) THEN transcribes, so Atelier's Language
    Teacher / Acting Coach (Phase 6) just call this directly:

        from backend.products.audio_studio import stt
        result = stt.transcribe(recording_path, language="es")   # pinned
        result = stt.transcribe(recording_path)                  # auto-detect

    Loading is handled here (through the Model Manager, with the
    one-product-at-a-time rule), so callers just get a `TranscriptResult`
    back.
    """
    manager = manager or model_manager.get_manager()
    acquire(manager, product_id)
    return render(path, language=language, on_progress=on_progress)
