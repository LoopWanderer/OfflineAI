"""narrate.py -- XTTS narration of the storybook (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 + `dev_phases/PHASE_6_ATELIER.md` Task 6.4:
"XTTS narration of the full book (or per page) via `tts.synthesize()`,
downloadable mp3/wav; Higgs used automatically if the optional pack is enabled".

This module is thin orchestration over the shared Audio Studio TTS engine
(§7.3 "Reuses the master-table jobs: ... XTTS (all narration/voices)"). It does
NOT reimplement synthesis -- it calls `tts.synthesize()`, the exact clean API
Task 5.2 built for this ("Atelier's Language Teacher, Acting Coach, and
Storyforge import this in Phase 6").

  * **Engine auto-select** -- Higgs is used automatically when the optional pack
    is enabled + present (`tts.higgs_available()`); otherwise XTTS-v2 (the
    default, all 7 languages). One line, honest about which engine ran.
  * **VRAM discipline** -- narration runs AFTER illustration, so the Flux base
    must be unloaded first. `tts.synthesize(product_id=STORYFORGE_PRODUCT_ID)`
    loads the TTS engine under Storyforge's OWN product-scope; we drop whatever
    Flux/VLM was resident first (`unload_product`) so the two never co-reside
    (§7.1 "never exceeds 16GB"). The Model-Manager unload/load lines are the
    engine-swap evidence.
  * **Full book OR per page** -- every page is synthesized (per-page play
    buttons); the per-page clips are then concatenated into ONE book clip
    (`audio_io.concat_wav_bytes`, a short pause between pages). Callers get both.
  * **Downloadable mp3/wav** -- WAV is ALWAYS produced (stdlib `wave`, no
    ffmpeg). MP3 is a best-effort convenience via pydub+ffmpeg; when ffmpeg is
    absent (the sandbox) the download is WAV-only with an honest note, and real
    MP3 encoding is a Phase-8 ledger row (the same ffmpeg touchpoint as the
    music mix, DV-208).

Sandbox (`01_SANDBOX_WORKFLOW.md`): `tts`'s MockXTTS/MockHiggs write valid
placeholder-tone WAVs keyed on language/voice/engine, so the whole narration
pipeline -- engine select, the swap, per-page synth, the book concat, WAV export
-- runs end to end here; only voice QUALITY is a Phase-8 ledger row.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from backend import config, model_manager
from backend.products.audio_studio import audio_io
from backend.products.audio_studio import tts as tts_engine

log = logging.getLogger("offline_ai.atelier.storyforge.narrate")

PRODUCT_ID = config.STORYFORGE_PRODUCT_ID

ProgressCb = Callable[[float, str], None]
VoiceArg = Union[str, Path, None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class NarrateError(RuntimeError):
    """Base class for everything this module raises."""


@dataclass
class PageNarration:
    """One page's narration clip."""

    page_index: int
    text: str
    wav_bytes: bytes
    duration_s: float


@dataclass
class NarrationResult:
    """The full narration: per-page clips + the concatenated book clip, plus the
    engine/backend/language facts the UI shows."""

    engine: str            # "xtts" | "higgs"
    backend: str           # "mock" | "real"
    language: str
    pages: List[PageNarration]
    book_wav_bytes: bytes
    book_duration_s: float
    higgs_used: bool
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Engine selection (Higgs auto when enabled + present)
# ---------------------------------------------------------------------------


def select_engine() -> str:
    """`"higgs"` when the optional pack is available (`tts.higgs_available()`),
    else `"xtts"` (§7.2 "Higgs used automatically if the optional pack is
    enabled")."""
    return (
        config.AUDIO_STUDIO_TTS_ENGINE_HIGGS
        if tts_engine.higgs_available()
        else config.AUDIO_STUDIO_TTS_ENGINE_XTTS
    )


def _engine_key(engine: str) -> str:
    return (
        config.STORYFORGE_TTS_EMOTIONAL_KEY
        if engine == config.AUDIO_STUDIO_TTS_ENGINE_HIGGS
        else config.STORYFORGE_TTS_KEY
    )


# ---------------------------------------------------------------------------
# MP3 (best-effort; WAV is always available)
# ---------------------------------------------------------------------------


def mp3_available() -> bool:
    """True iff a WAV can be transcoded to MP3 here (pydub + an ffmpeg binary).
    False in the sandbox (no ffmpeg) -> narration downloads as WAV only."""
    try:  # pragma: no cover - depends on the host having ffmpeg
        from pydub import AudioSegment  # noqa: F401
        from pydub.utils import which

        return bool(which("ffmpeg") or which("avconv"))
    except Exception:  # noqa: BLE001
        return False


def wav_to_mp3(wav_bytes: bytes) -> Optional[bytes]:  # pragma: no cover - ffmpeg path, Phase 8
    """Transcode a WAV blob to MP3 via pydub+ffmpeg, or `None` if ffmpeg is
    unavailable. Import-lazy so the sandbox never needs pydub/ffmpeg."""
    if not mp3_available():
        return None
    import io

    from pydub import AudioSegment

    try:
        seg = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")
        buffer = io.BytesIO()
        seg.export(buffer, format="mp3")
        return buffer.getvalue()
    except Exception as exc:  # noqa: BLE001
        log.warning("storyforge narrate: MP3 transcode failed (%s) -- WAV only", exc)
        return None


# ---------------------------------------------------------------------------
# Narration
# ---------------------------------------------------------------------------


def _page_texts(story: Dict[str, Any], only_indices: Optional[List[int]]) -> List[Dict[str, Any]]:
    pages = sorted(story.get("pages", []), key=lambda p: int(p.get("index", 0)))
    if only_indices is not None:
        wanted = set(only_indices)
        pages = [p for p in pages if int(p.get("index", -1)) in wanted]
    return [p for p in pages if (p.get("text") or "").strip()]


def narrate_book(
    story: Dict[str, Any],
    language: str,
    *,
    save_dir: Path,
    voice: VoiceArg = None,
    only_indices: Optional[List[int]] = None,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
) -> NarrationResult:
    """Narrate `story` in `language`: synthesize every page via
    `tts.synthesize()` (so callers get per-page clips), then concatenate them
    into ONE book clip. Auto-selects Higgs when the pack is enabled, else XTTS.

    Unloads any resident Flux/VLM under Storyforge's product-scope first so the
    TTS engine is the ONLY thing resident during narration (§7.1). Returns a
    `NarrationResult`; the service wraps the WAV (+ best-effort MP3) as
    downloads."""
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress

    if language not in config.STORYFORGE_NARRATION_LANGUAGES:
        raise NarrateError(
            f"unsupported narration language '{language}' -- must be one of "
            f"{sorted(config.STORYFORGE_NARRATION_LANGUAGES)}"
        )
    pages = _page_texts(story, only_indices)
    if not pages:
        raise NarrateError("this story has no page text to narrate")

    engine = select_engine()
    higgs_used = engine == config.AUDIO_STUDIO_TTS_ENGINE_HIGGS

    # Drop any resident Flux/VLM so TTS is the only engine during narration.
    # tts.synthesize(product_id=...) then loads the engine under our own scope.
    if manager.status().get("active_product") == PRODUCT_ID:
        manager.unload_product(PRODUCT_ID)

    log.info(
        "Storyforge: narrating %d page(s) in %s via %s (Higgs %s)",
        len(pages), language, engine, "on" if higgs_used else "off",
    )

    page_clips: List[PageNarration] = []
    total = len(pages)
    backend = "mock"
    for i, page in enumerate(pages):
        idx = int(page.get("index", i))
        progress(i / total, f"Narrating page {i + 1}/{total}…")
        out_path = save_dir / f"page_{idx}.wav"
        try:
            wav_path = tts_engine.synthesize(
                page.get("text", ""),
                language,
                voice,
                engine=engine,
                out_path=out_path,
                product_id=PRODUCT_ID,
                manager=manager,
            )
        except tts_engine.TTSError as exc:
            raise NarrateError(f"narration failed for page {idx + 1}: {exc}") from exc
        wav_bytes = Path(wav_path).read_bytes()
        duration = audio_io.probe_wav_duration_s(wav_bytes)
        page_clips.append(
            PageNarration(page_index=idx, text=page.get("text", ""),
                          wav_bytes=wav_bytes, duration_s=duration)
        )
        backend = tts_engine.get_synthesizer(engine).backend

    # Concatenate into a single book clip (a short pause between pages).
    book_wav = audio_io.concat_wav_bytes(
        [p.wav_bytes for p in page_clips],
        gap_s=config.STORYFORGE_NARRATION_PAGE_GAP_S,
    )
    book_duration = audio_io.probe_wav_duration_s(book_wav)
    progress(1.0, "Narration done")

    log.info(
        "Storyforge: narrated %d page(s), book clip ~%.1fs (%s/%s), est VRAM %.2fGB",
        len(page_clips), book_duration, engine, backend, manager.estimated_vram_gb(),
    )
    return NarrationResult(
        engine=engine,
        backend=backend,
        language=language,
        pages=page_clips,
        book_wav_bytes=book_wav,
        book_duration_s=book_duration,
        higgs_used=higgs_used,
        meta={
            "page_count": len(page_clips),
            "mp3_available": mp3_available(),
            "est_vram_gb": manager.estimated_vram_gb(),
        },
    )
