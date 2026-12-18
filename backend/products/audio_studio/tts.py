"""tts.py -- XTTS-v2 speech synthesis + voice cloning engine (Task 5.2).

`01_PROJECT_DESIGN.md` §5.3 ("XTTS-v2 -- plain narration and voice cloning
everywhere; all 7 languages") + Appendix C (XTTS-v2 non-commercial -- fine
for the personal use assumed here). This module is THE single voice engine
behind Audio Studio's Text->Speech and Clone Voice tabs, and it exposes the
clean internal API Atelier's Language Teacher imports (Phase 6):

    synthesize(text, lang, voice) -> Path      # a ready-to-play WAV file

**How it is served (`01_PROJECT_DESIGN.md` "How models are served").** XTTS is
an ``inprocess`` model (MODEL_TABLE key ``tts``, engine ``tts``, ~2.5GB): it
loads directly in Python, NOT through llama-server or ComfyUI. So the
loader/unloader pair below is registered with the Model Manager via
`register_inprocess()` (`register_with_manager`), exactly like whisper (Task
0.10). Acquiring ``tts`` runs the synthesizer's
`load()`; the service policy + one-product-at-a-time rule guarantee nothing
else is resident while it speaks; Release VRAM / leaving Audio Studio runs
`unload()`.

**The optional Higgs pack + the one-at-a-time swap.** Higgs Audio v2
(MODEL_TABLE key ``tts_emotional``, ~14GB, OFF by default) is the "rich
emotional narration" alternative. XTTS (~2.5GB) and Higgs (~14GB) cannot
co-reside on the 16GB card, so `acquire_engine()` UNLOADS whichever TTS
engine is resident before loading the other -- "load one at a time" (§5.3).
Higgs is gated behind `config.AUDIO_STUDIO_HIGGS_ENABLED` **and** a
weights-present check (`higgs_available()`).

**Long text -> chunk -> concatenate.** `synthesize()` splits text at sentence
boundaries into <=`AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS` chunks (each real XTTS
call stays in its comfortable length), renders each, and stitches them into
one clip with a short inter-chunk gap (`audio_io.concat_wav_bytes`) -- so a
multi-page narration works.

**Mock / real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2).** Behind the
`component_mode("tts")` switch:

  * ``RealXTTS`` / ``RealHiggs`` (written now, executed only in Phase 8):
    load the real weights via the Coqui ``TTS`` package / the Higgs serve
    engine on CUDA and render each chunk. Import-lazy so the sandbox never
    needs torch/TTS; missing packages/weights raise a clear
    `XTTSModelMissingError` / `HiggsModelMissingError`.
  * ``MockXTTS`` / ``MockHiggs`` (the sandbox default): NO torch, NO weights.
    Each chunk becomes a valid WAV placeholder tone whose PITCH is derived
    deterministically from the requested language + speaker (a built-in id or
    a cloned reference clip's bytes) + engine, so different languages/voices/
    engines produce audibly different, reproducible output; a sidecar JSON
    records exactly what was requested (the §2 "writes a valid short WAV
    tagged with the requested language/voice"). So the WHOLE pipeline --
    chunking, per-chunk render, concatenation, the session voice library, the
    Model-Manager lazy-load + engine swap -- runs end to end in the sandbox;
    only audio QUALITY / real cloning fidelity are Phase-8 ledger rows
    (docs/DEFERRED_VERIFICATION.md).

Both implementations honour the SAME `Synthesizer` contract, frozen here so
Phase 8 is a config flip plus debugging, not a rewrite. All Python is
OS-agnostic (`pathlib`, no shell-outs in the shared paths) so it behaves
identically on the Linux sandbox and the Windows production box.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import re
import struct
import tempfile
import threading
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:  # numpy is imported lazily, like the other engine modules
    import numpy as np

from backend import config, job_context, model_manager
from backend.products.audio_studio import numbers_ja

from . import audio_io

log = logging.getLogger("offline_ai.audio_studio.tts")

# A synthesis progress callback: (fraction 0..1, phase label).
ProgressCb = Callable[[float, str], None]

# Engine selectors (mirror config.AUDIO_STUDIO_TTS_ENGINE_*).
ENGINE_XTTS = config.AUDIO_STUDIO_TTS_ENGINE_XTTS      # "xtts"
ENGINE_HIGGS = config.AUDIO_STUDIO_TTS_ENGINE_HIGGS    # "higgs"

# engine selector -> MODEL_TABLE key it loads.
_ENGINE_KEY: Dict[str, str] = {
    ENGINE_XTTS: config.AUDIO_STUDIO_TTS_KEY,
    ENGINE_HIGGS: config.AUDIO_STUDIO_TTS_EMOTIONAL_KEY,
}
# A voice argument to the public API: None / a builtin id / a path to a
# reference clip (str or Path).
VoiceArg = Union[None, str, Path]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TTSError(RuntimeError):
    """Base class for everything this module raises."""


class XTTSModelMissingError(TTSError):
    """The real XTTS-v2 package/weights are not installed/available. Only the
    REAL path raises this (Phase 8); the sandbox mock never needs them."""


class HiggsModelMissingError(TTSError):
    """The real Higgs Audio v2 package/weights are not installed/available."""


class HiggsUnavailableError(TTSError):
    """Higgs was requested but is not enabled (config flag off) or its
    weights are absent. Mapped to a clean 422 by the router."""


class UnsupportedLanguageError(TTSError, ValueError):
    """A language outside the supported set (config.AUDIO_STUDIO_LANGUAGES)."""


class SpeechNotInstalledError(TTSError):
    """XTTS knows the language, but a package it needs for it isn't installed."""


class UnknownEngineError(TTSError, ValueError):
    """An engine selector that is neither 'xtts' nor 'higgs'."""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class SynthResult:
    """The output of one synthesis: the WAV file + the facts the UI/tests
    read. `wav_path` lives under a caller-chosen dir (the session temp tree
    for the tab; a temp file for the bare `synthesize()` API)."""

    wav_path: Path
    sample_rate: int
    duration_s: float
    engine: str          # "xtts" | "higgs"
    backend: str         # "mock" | "real"
    language: str
    speaker_label: str   # "default" or the cloned voice's name
    cloned: bool
    n_chunks: int
    meta: Dict[str, object] = field(default_factory=dict)

    def to_public(self) -> Dict[str, object]:
        return {
            "engine": self.engine,
            "backend": self.backend,
            "language": self.language,
            "speaker_label": self.speaker_label,
            "cloned": self.cloned,
            "n_chunks": self.n_chunks,
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 2),
        }


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# Sentence chunking (pure Python -- runs for real in the sandbox)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md`/Task 5.2: "chunk long text at sentence boundaries and
# concatenate so multi-page narration works". Sentence-terminating punctuation
# spans Latin (. ! ? ...) and CJK (. ! ? ...) so the seven languages all split
# sensibly; explicit newlines are always hard breaks.

_END_PUNCT = ".!?…。！？"          # . ! ? ...  CJK . ! ?
_SENTENCE_TRAILERS = "\"'”’)）]】》"  # closing quotes/brackets


def split_sentences(text: str) -> List[str]:
    """Split `text` into sentences. Robust across the 7 languages: it scans
    for sentence-ending punctuation (Latin + CJK) and treats newlines as hard
    breaks, so it needs no NLP model and behaves identically everywhere."""
    sentences: List[str] = []
    for paragraph in re.split(r"[\r\n]+", (text or "").strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        buffer: List[str] = []
        i, n = 0, len(paragraph)
        while i < n:
            ch = paragraph[i]
            buffer.append(ch)
            if ch in _END_PUNCT:
                j = i + 1
                # absorb runs of end-punct and any trailing quotes/brackets
                while j < n and (paragraph[j] in _END_PUNCT or paragraph[j] in _SENTENCE_TRAILERS):
                    buffer.append(paragraph[j])
                    j += 1
                sentence = "".join(buffer).strip()
                if sentence:
                    sentences.append(sentence)
                buffer = []
                i = j
                continue
            i += 1
        tail = "".join(buffer).strip()
        if tail:
            sentences.append(tail)
    return sentences


def _hard_wrap(sentence: str, max_chars: int) -> List[str]:
    """Wrap one over-long sentence into <=`max_chars` pieces at word
    boundaries where possible, hard-slicing a word longer than the budget
    (the CJK / no-spaces case)."""
    pieces: List[str] = []
    current = ""
    for word in sentence.split(" "):
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            while len(word) > max_chars:
                # Chinese and Japanese: rather after a comma than in the middle of a word.
                comma = max(word.rfind(mark, max_chars // 3, max_chars) for mark in "，、；：")
                cut = comma + 1 if comma > 0 else max_chars
                pieces.append(word[:cut])
                word = word[cut:]
            if word:
                pieces.append(word)
            continue
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, max_chars: Optional[int] = None) -> List[str]:
    """Group `text`'s sentences into chunks no longer than `max_chars`
    (default `config.AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS`), splitting at sentence
    boundaries and hard-wrapping any single sentence that exceeds the budget.
    Returns [] for empty/whitespace text."""
    budget = max(1, int(max_chars if max_chars is not None else config.AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS))
    chunks: List[str] = []
    current = ""
    for sentence in split_sentences(text):
        if len(sentence) > budget:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_wrap(sentence, budget))
            continue
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= budget:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# What XTTS-v2 needs to know about a language (KI-197)
# ---------------------------------------------------------------------------

# The app's code -> XTTS's own, where they differ.
_XTTS_LANGUAGE = {"zh": "zh-cn"}
# XTTS cuts off longer sentences (its tokenizer's `char_limits`).
_XTTS_MAX_CHARS = {"es": 239, "ru": 182, "zh": 82, "ja": 71}
# The packages that turn the text into sounds, beside coqui-tts itself.
_XTTS_PACKAGES = {"zh": ("pypinyin",), "ja": ("cutlet", "fugashi", "unidic_lite")}


def for_xtts(text: str, language: str) -> str:
    """`text` as XTTS has to get it: Japanese numbers as words (KI-234). In the other
    languages it writes them out itself."""
    return numbers_ja.say_numbers(text) if language == "ja" else text


def missing_packages(language: str) -> List[str]:
    """What real speech in `language` needs and this computer doesn't have."""
    if config.component_mode("tts") != "real":
        return []
    return [name for name in _XTTS_PACKAGES.get(language, ())
            if importlib.util.find_spec(name) is None]


def check_language(language: str) -> None:
    """Raise before any model is loaded when `language` can't be spoken here."""
    if language not in config.AUDIO_STUDIO_LANGUAGES:
        raise UnsupportedLanguageError(
            f"unsupported language '{language}' -- must be one of "
            f"{sorted(config.AUDIO_STUDIO_LANGUAGES)}"
        )
    missing = missing_packages(language)
    if missing:
        name = config.AUDIO_STUDIO_LANGUAGES[language]
        log.warning("%s speech needs: %s (docs/INSTALL_LINUX.md §5a)", name, ", ".join(missing))
        raise SpeechNotInstalledError(
            f"{name} speech isn't installed on this computer. The install guide says how to "
            "add it (docs/INSTALL_LINUX.md, section 5a). The other languages work without it."
        )


# ---------------------------------------------------------------------------
# Words nobody wrote (KI-198)
# ---------------------------------------------------------------------------
# XTTS sometimes goes on talking after a sentence, up to 9 s of made-up words, most
# often after a very short one. Only the length gives it away. Measured on 75 clips in
# five languages: no right one was longer than `_TOO_LONG` times what `expected_speech_s`
# says, and 6 of the 11 with made-up words were. The other five had one more word each.

_TOO_LONG = 1.5
_SAME_LENGTH = 1.3  # takes that differ by less than this: a slow voice, not made-up words
# German (KI-352): "Guten Morgen." came out three to six times too long in 6 of 8 takes on the
# card, once in all three. A German take this many times too long has made-up words, so it is
# never taken for a slow voice; when every take is, the sentence gets more. Other languages
# stay as KI-198 left them.
_FAR_TOO_LONG = 3.0
_MORE_TAKES = {"de": 2}


def expected_speech_s(text: str, language: str = "en") -> float:
    """About how long it takes to say `text`, from its letters, signs and pauses."""
    seconds = 0.35
    for word in re.findall(r"\S+", text):
        letters = [c for c in word if c.isalnum()]
        spelled = len(letters) > 1 and all(c.isascii() and c.isupper() for c in letters)  # "USA"
        for char in word:
            if char.isnumeric() and char.isascii():
                seconds += 0.5  # "1999" is many more letters when spoken
            elif "\u3040" <= char <= "\u30ff":
                seconds += 0.14  # kana
            elif "\u3400" <= char <= "\u9fff":
                seconds += 0.28 if language == "ja" else 0.2
            elif char.isalnum():
                seconds += 0.35 if spelled else 0.075
            elif char in "%‰€$£¥°&@#+=":
                seconds += 0.6
            elif char in ",;:–—…(，、；：（.!?。！？":
                seconds += 0.3
    return seconds - (0.3 if text.rstrip()[-1:] in tuple(".!?…。！？") else 0.0)


def _without_full_stop(sentence: str, language: str) -> str:
    """The sentence as XTTS gets it. A final full stop makes it go on with words of its own:
    Russian 6 of 15 with it, none without (KI-198); German, every one of the 10 clips with
    made-up words in four runs ended in one, none of those with "?" (KI-352). In Russian the
    pause after the sentence stayed as long; German's is checked in DV-439. "!", "?" and "…"
    stay, and so does a German ordinal ("am 3.")."""
    if language == "ru" and re.search(r"[^.]\.$", sentence):
        return sentence[:-1]
    if language == "de" and re.search(r"[^.\d]\.$", sentence):
        return sentence[:-1]
    return sentence


def speech_length_s(samples: "np.ndarray", sample_rate: int) -> float:
    """The seconds up to the last sound: XTTS ends each sentence with silence."""
    import numpy as np

    step = max(1, int(sample_rate * 0.02))
    frames = np.asarray(samples, dtype=np.float32)
    frames = frames[: len(frames) // step * step].reshape(-1, step)
    if not len(frames):
        return 0.0
    loud = np.sqrt((frames ** 2).mean(axis=1))
    heard = np.flatnonzero(loud > max(1e-4, 0.06 * float(np.percentile(loud, 90))))
    return float((heard[-1] + 1) * step / sample_rate) if len(heard) else 0.0


# ---------------------------------------------------------------------------
# The synthesizer contract (mock + real share it)
# ---------------------------------------------------------------------------


class Synthesizer(ABC):
    """The frozen interface the Model Manager drives and the service calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `synthesize`
    is the one operation -- it owns the chunk -> render -> concatenate
    orchestration so both engines and both mock/real backends share it, and
    delegates only the per-chunk render to `_render_chunk_wav`. Thread-safety:
    one synthesis runs at a time under the Model Manager's
    product lock, but `load()`/`unload()` can be called from Release VRAM on
    another thread, so the loaded flag is guarded."""

    engine: str = "?"     # "xtts" | "higgs" -- set by subclass
    backend: str = "?"    # "mock" | "real" -- set by subclass

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def sample_rate(self) -> int:
        """The engine's output sample rate. Mock uses the configured XTTS rate;
        the real path overrides this with the model's actual rate after load."""
        return config.AUDIO_STUDIO_TTS_SAMPLE_RATE

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            job_context.check_cancelled()  # a stopped job doesn't load its model again
            self._do_load()
            self._loaded = True

    def unload(self) -> None:
        with self._lock:
            if not self._loaded:
                return
            self._do_unload()
            self._loaded = False

    @abstractmethod
    def _do_load(self) -> None: ...

    @abstractmethod
    def _do_unload(self) -> None: ...

    @abstractmethod
    def _render_chunk_wav(
        self,
        text: str,
        language: str,
        *,
        speaker_wav: Optional[Path],
        builtin_speaker: Optional[str],
    ) -> bytes:
        """Render ONE chunk of text to a mono PCM16 WAV blob at
        `self.sample_rate`. `speaker_wav` set => clone that reference clip;
        otherwise use `builtin_speaker` (or the engine's default)."""

    # -- the one operation ----------------------------------------------------

    def synthesize(
        self,
        text: str,
        language: str,
        *,
        speaker_wav: Optional[Path] = None,
        builtin_speaker: Optional[str] = None,
        out_path: Path,
        on_progress: Optional[ProgressCb] = None,
        speaker_label: str = "default",
        cloned: bool = False,
    ) -> SynthResult:
        """Chunk `text` at sentence boundaries, render each chunk, and stitch
        them into one WAV at `out_path`, returning a `SynthResult`."""
        progress = on_progress or _noop_progress
        # The Model Manager acquire() already loaded us; be defensive so a
        # direct call still works.
        self.load()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        limit = config.AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS
        spoken = for_xtts(text, language) if self.engine == ENGINE_XTTS else text
        chunks = chunk_text(spoken, min(limit, _XTTS_MAX_CHARS.get(language, limit)))
        if not chunks:
            raise TTSError("no speakable text after sentence chunking")

        wav_chunks: List[bytes] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            progress(
                0.95 * idx / total,
                f"Synthesizing sentence {idx + 1}/{total} ({language})",
            )
            with job_context.uninterruptible(self.engine):  # one sentence
                wav_chunks.append(
                    self._render_chunk_wav(
                        chunk, language, speaker_wav=speaker_wav, builtin_speaker=builtin_speaker
                    )
                )
            self._stage_pause()

        progress(0.97, "Joining audio")
        final = audio_io.concat_wav_bytes(
            wav_chunks,
            gap_s=config.AUDIO_STUDIO_TTS_CHUNK_GAP_S,
            sample_rate=self.sample_rate,
        )
        out_path.write_bytes(final)
        duration = audio_io.probe_wav_duration_s(final)

        self._write_sidecar(
            out_path,
            {
                "engine": self.engine,
                "backend": self.backend,
                "language": language,
                "speaker_label": speaker_label,
                "cloned": cloned,
                "builtin_speaker": None if cloned else (builtin_speaker or config.AUDIO_STUDIO_XTTS_DEFAULT_SPEAKER),
                "n_chunks": total,
                "chunk_chars": [len(c) for c in chunks],
                "sample_rate": self.sample_rate,
                "duration_s": round(duration, 3),
                "note": (
                    "mock synthesizer -- placeholder tone keyed on language/voice/"
                    "engine; audio quality + real cloning fidelity are Phase-8 ledger "
                    "rows (docs/DEFERRED_VERIFICATION.md)"
                    if self.backend == "mock"
                    else "real synthesis"
                ),
            },
        )
        progress(1.0, "Done")
        log.info(
            "[%s %s] synthesized %d chunk(s) of %s -> %s (%.2fs @ %dHz, speaker=%s%s)",
            self.backend, self.engine, total, language, out_path.name, duration,
            self.sample_rate, speaker_label, " (cloned)" if cloned else "",
        )
        return SynthResult(
            wav_path=out_path,
            sample_rate=self.sample_rate,
            duration_s=duration,
            engine=self.engine,
            backend=self.backend,
            language=language,
            speaker_label=speaker_label,
            cloned=cloned,
            n_chunks=total,
            meta={"chunk_chars": [len(c) for c in chunks]},
        )

    # -- helpers --------------------------------------------------------------

    def _stage_pause(self) -> None:
        """A small artificial per-chunk pause so a MOCK sandbox synthesis
        visibly advances its progress bar (no-op in the pytest default and in
        real mode). Read dynamically so a caller can override it."""
        if self.backend != "mock":
            return
        delay = getattr(config, "AUDIO_STUDIO_TTS_MOCK_STAGE_DELAY_S", 0.0)
        if delay > 0:
            import time

            time.sleep(delay)

    @staticmethod
    def _write_sidecar(out_path: Path, payload: Dict[str, object]) -> None:
        try:
            out_path.with_suffix(".json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            log.debug("tts sidecar write skipped for %s", out_path, exc_info=True)


# ---------------------------------------------------------------------------
# Mock synthesizers (sandbox / component_mode("tts") == "mock")
# ---------------------------------------------------------------------------
# Deterministic placeholder tones. The whole point of the mock is that the
# same request always yields the same audio AND that language / voice /
# engine each shift the pitch, so a test (and a human listening to the demo)
# can tell "en default", "fr cloned", and "higgs" apart.

# Per-language base pitch (Hz) -- arbitrary but distinct and spread out.
_MOCK_LANG_BASE_HZ: Dict[str, float] = {
    "en": 210.0, "es": 233.0, "fr": 247.0, "de": 262.0,
    "ru": 294.0, "zh": 330.0, "ja": 349.0,
}
# Higgs sits in a distinct pitch region so its mock output never collides with
# XTTS's for the same language/voice.
_MOCK_ENGINE_OFFSET_HZ: Dict[str, float] = {ENGINE_XTTS: 0.0, ENGINE_HIGGS: 130.0}


def _stable_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def _mock_tone_wav(duration_s: float, freq_hz: float, sample_rate: int) -> bytes:
    """A valid mono 16-bit PCM WAV of a sine tone, built by tiling ONE
    precomputed period (fast + deterministic, no per-sample Python loop over
    the whole clip), so even a long multi-chunk mock narration is cheap."""
    n_samples = max(1, int(round(max(0.0, duration_s) * sample_rate)))
    period = max(1, int(round(sample_rate / max(1.0, freq_hz))))
    amplitude = int(0.2 * 32767)
    one_period = bytearray()
    for i in range(period):
        one_period += struct.pack("<h", int(amplitude * math.sin(2 * math.pi * i / period)))
    reps = n_samples // period + 1
    frames = (bytes(one_period) * reps)[: n_samples * 2]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frames)
    return buffer.getvalue()


class _MockSynthesizer(Synthesizer):
    """Shared mock behaviour for both engines. No torch, no weights, no GPU."""

    backend = "mock"

    def _do_load(self) -> None:
        spec = config.MODEL_TABLE[_ENGINE_KEY[self.engine]]
        log.info(
            "[mock %s] 'loaded' %s (no real weights in mock mode; est ~%.1fGB "
            "reserved on the meter)", self.engine, spec.model_id, spec.vram_gb,
        )

    def _do_unload(self) -> None:
        log.info("[mock %s] 'unloaded'", self.engine)

    @staticmethod
    def _signature(speaker_wav: Optional[Path], builtin_speaker: Optional[str]) -> str:
        """A stable per-voice signature: a hash of the reference clip's bytes
        for a cloned voice (so different references => different pitch, proving
        the clip flows through), or the builtin speaker name otherwise."""
        if speaker_wav is not None:
            try:
                data = Path(speaker_wav).read_bytes()
            except OSError:
                data = str(speaker_wav).encode("utf-8")
            return "clone:" + hashlib.sha1(data).hexdigest()[:16]
        return "builtin:" + (builtin_speaker or config.AUDIO_STUDIO_XTTS_DEFAULT_SPEAKER)

    def _render_chunk_wav(
        self,
        text: str,
        language: str,
        *,
        speaker_wav: Optional[Path],
        builtin_speaker: Optional[str],
    ) -> bytes:
        signature = self._signature(speaker_wav, builtin_speaker)
        base = _MOCK_LANG_BASE_HZ.get(language, 220.0)
        speaker_offset = _stable_int(f"{self.engine}|{signature}") % 80  # 0..79 Hz
        chunk_jitter = (_stable_int(text) % 11) - 5                      # -5..+5 Hz
        freq = base + speaker_offset + chunk_jitter + _MOCK_ENGINE_OFFSET_HZ.get(self.engine, 0.0)
        seconds_per_char = config.AUDIO_STUDIO_MOCK_SECONDS_PER_CHAR
        duration = max(
            config.AUDIO_STUDIO_MOCK_MIN_DURATION_S,
            min(config.AUDIO_STUDIO_TTS_MOCK_MAX_CHUNK_S, len(text) * seconds_per_char),
        )
        return _mock_tone_wav(duration, freq, self.sample_rate)


class MockXTTS(_MockSynthesizer):
    engine = ENGINE_XTTS


class MockHiggs(_MockSynthesizer):
    engine = ENGINE_HIGGS


# ---------------------------------------------------------------------------
# Real synthesizers (written now, executed in Phase 8)
# ---------------------------------------------------------------------------


def _resolve_device(preference: str) -> str:  # pragma: no cover - real path, Phase 8
    """Resolve device='auto' to cuda-if-available-else-cpu; pass anything
    else through unchanged."""
    if preference and preference != "auto":
        return preference
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _empty_cuda_cache() -> None:  # pragma: no cover - real path, Phase 8
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        log.debug("torch cache clear on TTS unload skipped", exc_info=True)


class RealXTTS(Synthesizer):
    """The real XTTS-v2 path via the ``TTS`` package. Import-lazy so the
    sandbox never needs torch/TTS; blind-authored from Coqui TTS's documented
    `TTS.api.TTS` / `tts_to_file` interface and reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md). Missing package/weights raise a clear
    `XTTSModelMissingError`."""

    engine = ENGINE_XTTS
    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._tts = None
        self._sample_rate = config.AUDIO_STUDIO_TTS_SAMPLE_RATE
        self._pace: Dict[Tuple[str, str], float] = {}  # (voice, language) -> how slow it is

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        try:
            import torch  # noqa: F401
            from TTS.api import TTS
        except Exception as exc:  # noqa: BLE001
            raise XTTSModelMissingError(
                "XTTS-v2 is not installed. Install the `TTS` (coqui-tts) package "
                "+ a torch build and fetch the weights (scripts/download_all.py) "
                "before flipping COMPONENT_MODE['tts'] to 'real'. Underlying "
                f"error: {exc}"
            ) from exc
        device = _resolve_device(config.AUDIO_STUDIO_XTTS_DEVICE)
        try:
            tts = TTS(config.AUDIO_STUDIO_XTTS_MODEL_ID)
            tts.to(device)
        except Exception as exc:  # noqa: BLE001
            raise XTTSModelMissingError(
                f"could not load XTTS-v2 '{config.AUDIO_STUDIO_XTTS_MODEL_ID}' onto "
                f"{device}: {exc}"
            ) from exc
        self._tts = tts
        try:
            self._sample_rate = int(tts.synthesizer.output_sample_rate)
        except Exception:  # noqa: BLE001
            log.debug("could not read XTTS output_sample_rate -- keeping %d", self._sample_rate)
        log.info("XTTS-v2 loaded onto %s (%dHz)", device, self._sample_rate)

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        self._tts = None
        _empty_cuda_cache()
        log.info("XTTS-v2 unloaded")

    def _render_chunk_wav(
        self,
        text: str,
        language: str,
        *,
        speaker_wav: Optional[Path],
        builtin_speaker: Optional[str],
    ) -> bytes:
        voice = ({"speaker_wav": str(speaker_wav)} if speaker_wav is not None else
                 {"speaker": builtin_speaker or config.AUDIO_STUDIO_XTTS_DEFAULT_SPEAKER})
        code = _XTTS_LANGUAGE.get(language, language)
        # Render to a temp WAV then read it back, so concatenation stays on the
        # single uniform-format path (the driver never juggles float arrays).
        handle, tmp_name = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        tmp_path = Path(tmp_name)
        try:
            import numpy as np

            # Sentence by sentence, split by XTTS itself as `tts_to_file` would, so
            # that each can be looked at on its own.
            sentences = self._tts.synthesizer.split_into_sentences(text, code) or [text]
            spoken = [self._speak(s, language, code, voice) for s in sentences]
            self._tts.synthesizer.save_wav(np.concatenate(spoken), str(tmp_path))
            return tmp_path.read_bytes()
        except (TTSError, job_context.JobCancelledError):
            raise
        except Exception as exc:
            log.exception("XTTS could not speak a text in '%s'", language)
            raise TTSError(
                f"The voice engine couldn't speak this text ({type(exc).__name__}: {exc})."
            ) from exc
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

    def _speak(self, sentence: str, language: str, code: str, voice: Dict[str, str]) -> "np.ndarray":
        """One sentence. When it comes out far too long, XTTS has gone on with words of its
        own: it is spoken again, and the shortest take is kept (KI-198). A German sentence
        whose every take is far too long gets more takes (KI-352)."""
        import numpy as np

        sentence = _without_full_stop(sentence, language)
        key = (*voice.values(), language)
        usual = expected_speech_s(sentence, language) * self._pace.get(key, 1.0)
        more = _MORE_TAKES.get(language, 0)
        takes: List[Tuple[float, "np.ndarray"]] = []
        allowed = 1 + max(0, config.AUDIO_STUDIO_XTTS_EXTRA_TAKES)
        more_given = False
        while len(takes) < allowed:
            job_context.check_cancelled()
            samples = np.asarray(
                self._tts.tts(text=sentence, language=code, split_sentences=False, **voice),
                dtype=np.float32,
            )
            length = speech_length_s(samples, self._sample_rate)
            takes.append((length, samples))
            if length <= _TOO_LONG * usual:
                break
            log.info("XTTS: %.1f s for a sentence of about %.1f s (%d characters, %s), "
                     "probably words of its own", length, usual, len(sentence), language)
            if (more and not more_given and 1 < len(takes) == allowed
                    and all(took >= _FAR_TOO_LONG * usual for took, _ in takes)):
                more_given, allowed = True, allowed + more
                log.info("XTTS: every take was far too long; %d more", more)
        shortest, samples = min(takes, key=lambda take: take[0])
        longest = max(length for length, _ in takes)
        if more and shortest >= _FAR_TOO_LONG * usual:
            return samples  # made-up words every time, not a slow voice: learn no pace from it
        if len(takes) > 1 and shortest > _TOO_LONG * usual and longest <= _SAME_LENGTH * shortest:
            # Every take took about as long: this voice speaks slowly. Don't ask again.
            self._pace[key] = self._pace.get(key, 1.0) * shortest / usual
            log.info("XTTS: this voice takes %.1f times the usual time", self._pace[key])
        return samples


class RealHiggs(Synthesizer):
    """The real Higgs Audio v2 path via the ``boson_multimodal`` serve engine.
    Import-lazy + blind-authored from the higgs-audio-v2 documented API and
    reconciled in Phase 8 (docs/DEFERRED_VERIFICATION.md). Missing package/
    weights raise a clear `HiggsModelMissingError`. Higgs is a plain-narration
    engine here (cloning is XTTS's job), so a reference clip is passed through
    best-effort but not required."""

    engine = ENGINE_HIGGS
    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._engine = None
        self._sample_rate = config.AUDIO_STUDIO_TTS_SAMPLE_RATE

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        try:
            import torch  # noqa: F401
            from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine
        except Exception as exc:  # noqa: BLE001
            raise HiggsModelMissingError(
                "Higgs Audio v2 is not installed. Install the higgs-audio "
                "package (boson_multimodal) + a torch build and fetch the "
                "weights before enabling the pack. Underlying error: "
                f"{exc}"
            ) from exc
        device = _resolve_device(config.AUDIO_STUDIO_HIGGS_DEVICE)
        try:
            self._engine = HiggsAudioServeEngine(
                model_name_or_path=config.AUDIO_STUDIO_HIGGS_MODEL_ID,
                audio_tokenizer_name_or_path=config.AUDIO_STUDIO_HIGGS_TOKENIZER_ID,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001
            raise HiggsModelMissingError(
                f"could not load Higgs Audio v2 '{config.AUDIO_STUDIO_HIGGS_MODEL_ID}' "
                f"onto {device}: {exc}"
            ) from exc
        log.info("Higgs Audio v2 loaded onto %s", device)

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        self._engine = None
        _empty_cuda_cache()
        log.info("Higgs Audio v2 unloaded")

    def _render_chunk_wav(  # pragma: no cover - real path, Phase 8
        self,
        text: str,
        language: str,
        *,
        speaker_wav: Optional[Path],
        builtin_speaker: Optional[str],
    ) -> bytes:
        import numpy as np
        from boson_multimodal.data_types import ChatMLSample, Message

        sample = ChatMLSample(messages=[Message(role="user", content=text)])
        output = self._engine.generate(
            chat_ml_sample=sample,
            max_new_tokens=1024,
            temperature=0.7,
        )
        waveform = np.asarray(output.audio, dtype=np.float32).reshape(-1)
        self._sample_rate = int(getattr(output, "sampling_rate", self._sample_rate))
        pcm16 = np.clip(waveform, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype("<i2").tobytes()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self._sample_rate)
            wav_file.writeframes(pcm16)
        return buffer.getvalue()


# ---------------------------------------------------------------------------
# Engine registry + Model-Manager integration
# ---------------------------------------------------------------------------

_synthesizers: Dict[str, Synthesizer] = {}
_guard = threading.Lock()


def build_synthesizer(engine: str) -> Synthesizer:
    """Construct the mock or real synthesizer for `engine` per
    `component_mode('tts')`. (Public so a Phase-8 check / a test can build one
    directly.)"""
    real = config.component_mode("tts") == "real"
    if engine == ENGINE_XTTS:
        return RealXTTS() if real else MockXTTS()
    if engine == ENGINE_HIGGS:
        return RealHiggs() if real else MockHiggs()
    raise UnknownEngineError(
        f"unknown TTS engine '{engine}' -- must be '{ENGINE_XTTS}' or '{ENGINE_HIGGS}'"
    )


def get_synthesizer(engine: str) -> Synthesizer:
    """The app-wide synthesizer for `engine` (created lazily, thread-safe)."""
    with _guard:
        synth = _synthesizers.get(engine)
        if synth is None:
            synth = build_synthesizer(engine)
            _synthesizers[engine] = synth
        return synth


def reset_synthesizers() -> None:
    """Drop the cached synthesizers (tests use this to flip modes cleanly)."""
    with _guard:
        for synth in _synthesizers.values():
            try:
                synth.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_synthesizers: unload failed (ignored)", exc_info=True)
        _synthesizers.clear()


def register_with_manager(manager) -> None:
    """Register BOTH TTS engines' in-process loader/unloader pairs so the
    Model Manager owns their lifecycle (like whisper's `register_whisper_with_manager`).
    Idempotent -- `register_inprocess` just (re)sets the callable pairs, which
    drive the shared synthesizer singletons (mock or real)."""
    manager.register_inprocess(
        config.AUDIO_STUDIO_TTS_KEY,
        loader=lambda spec: get_synthesizer(ENGINE_XTTS).load(),
        unloader=lambda spec: get_synthesizer(ENGINE_XTTS).unload(),
    )
    manager.register_inprocess(
        config.AUDIO_STUDIO_TTS_EMOTIONAL_KEY,
        loader=lambda spec: get_synthesizer(ENGINE_HIGGS).load(),
        unloader=lambda spec: get_synthesizer(ENGINE_HIGGS).unload(),
    )


# ---------------------------------------------------------------------------
# Higgs availability (config flag + weights-present check)
# ---------------------------------------------------------------------------


def higgs_available() -> bool:
    """True iff the Higgs pack may be used: the config flag is ON **and**
    (in real mode) its weights are present. In mock mode the mock Higgs engine
    is always "present" when the flag is on, so the one-at-a-time swap is
    demonstrable in the sandbox without the ~14GB download."""
    if not config.AUDIO_STUDIO_HIGGS_ENABLED:
        return False
    if config.component_mode("tts") == "mock":
        return True
    return _higgs_weights_present()


def _higgs_weights_present() -> bool:  # pragma: no cover - real check, Phase 8
    root = config.AUDIO_STUDIO_HIGGS_WEIGHTS_DIR
    if not root.exists():
        return False
    repo_dir = "models--" + config.AUDIO_STUDIO_HIGGS_MODEL_ID.replace("/", "--")
    return (root / repo_dir).exists()


# ---------------------------------------------------------------------------
# Acquisition (the one-at-a-time engine swap) + the render/synthesize APIs
# ---------------------------------------------------------------------------


def acquire_engine(manager, engine: str, product_id: Optional[str] = None) -> dict:
    """Make `engine`'s model resident for `product_id` through the Model
    Manager, SWAPPING out whatever OTHER Audio Studio engine is resident under
    this product first -- XTTS (~2.5GB), Higgs (~14GB), whisper, and
    ACE-Step must never co-reside on the 16GB card ("load one at a time",
    §5.3/§5.4/§5.5, Task 5.6). Returns the post-acquire status.

    (A switch from a *different* product is handled by the Model Manager's own
    one-product-at-a-time rule; every Audio Studio tab shares ONE product id,
    so this additionally covers the WITHIN-product swap that rule does not:
    both the TTS-family swap -- XTTS<->Higgs -- and the cross-engine swap --
    TTS<->STT<->ACE-Step.)"""
    product_id = product_id or config.AUDIO_STUDIO_PRODUCT_ID
    if engine not in _ENGINE_KEY:
        raise UnknownEngineError(
            f"unknown TTS engine '{engine}' -- must be '{ENGINE_XTTS}' or '{ENGINE_HIGGS}'"
        )
    if engine == ENGINE_HIGGS and not higgs_available():
        raise HiggsUnavailableError(
            "the Higgs Audio v2 pack is not available -- enable it "
            "(OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED=1) and install its weights "
            "first; XTTS-v2 remains the default voice engine"
        )
    register_with_manager(manager)
    target_key = _ENGINE_KEY[engine]
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings_resident = loaded & (set(config.AUDIO_STUDIO_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and siblings_resident:
        log.info(
            "Audio Studio: swapping engine -- unloading %s before loading "
            "'%s' (load one at a time, §5.3)",
            sorted(siblings_resident), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def render(
    engine: str,
    text: str,
    language: str,
    *,
    speaker_wav: Optional[Path] = None,
    builtin_speaker: Optional[str] = None,
    out_path: Path,
    on_progress: Optional[ProgressCb] = None,
    speaker_label: str = "default",
    cloned: bool = False,
) -> SynthResult:
    """Render `text` with an ALREADY-ACQUIRED engine (the service acquires in
    its request handler for early failure reporting, then calls this from the
    background job). Validates the language and delegates to the synthesizer."""
    check_language(language)
    if engine not in _ENGINE_KEY:
        raise UnknownEngineError(f"unknown TTS engine '{engine}'")
    return get_synthesizer(engine).synthesize(
        text,
        language,
        speaker_wav=speaker_wav,
        builtin_speaker=builtin_speaker,
        out_path=out_path,
        on_progress=on_progress,
        speaker_label=speaker_label,
        cloned=cloned,
    )


def synthesize(
    text: str,
    lang: str,
    voice: VoiceArg = None,
    *,
    engine: str = ENGINE_XTTS,
    out_path: Optional[Union[str, Path]] = None,
    product_id: Optional[str] = None,
    builtin_speaker: Optional[str] = None,
    on_progress: Optional[ProgressCb] = None,
    manager=None,
) -> Path:
    """THE clean internal API (Task 5.2 deliverable #4). Turn `text` into a
    ready-to-play WAV file and return its path.

    Atelier's Language Teacher imports this (Phase 6):

        from backend.products.audio_studio import tts
        wav_path = tts.synthesize("Bonjour le monde", "fr")                 # default voice
        wav_path = tts.synthesize("Hello", "en", "/path/ref.wav")           # cloned voice
        wav_path = tts.synthesize(line, "en", voice, product_id="atelier")  # under Atelier's product

    Parameters
    ----------
    text : the text to speak (chunked at sentence boundaries and concatenated
        so multi-page input works).
    lang : one of `config.AUDIO_STUDIO_LANGUAGES` (en/es/fr/de/ru/zh/ja);
        raises `UnsupportedLanguageError` otherwise.
    voice : ``None`` / ``"default"`` / a built-in id -> the default built-in
        narrator; a filesystem path (str or Path) to a reference clip -> a
        cloned voice.
    engine : ``"xtts"`` (default) or ``"higgs"`` (raises `HiggsUnavailableError`
        unless the pack is enabled + present).
    out_path : where to write the WAV (a temp file is created if omitted).
    product_id : the Model-Manager product to acquire under (defaults to Audio
        Studio; Atelier passes its own so the one-product-at-a-time rule
        unloads the VLM first).

    Loading is handled here (through the Model Manager, with the one-at-a-time
    engine swap), so callers just get a WAV path back.
    """
    check_language(lang)
    manager = manager or model_manager.get_manager()
    acquire_engine(manager, engine, product_id)
    speaker_wav, resolved_builtin, label, cloned = _resolve_voice(voice, builtin_speaker)
    target = Path(out_path) if out_path is not None else _default_out_path()
    result = render(
        engine,
        text,
        lang,
        speaker_wav=speaker_wav,
        builtin_speaker=resolved_builtin,
        out_path=target,
        on_progress=on_progress,
        speaker_label=label,
        cloned=cloned,
    )
    return result.wav_path


def _resolve_voice(
    voice: VoiceArg, builtin_speaker: Optional[str]
) -> Tuple[Optional[Path], Optional[str], str, bool]:
    """Map a `voice` argument to `(speaker_wav, builtin_speaker, label, cloned)`.

    A filesystem path to an existing file => a cloned voice (that reference
    clip); ``None``/``"default"``/``"builtin"`` => the default narrator; any
    other string => a named built-in speaker."""
    if voice is None:
        return None, builtin_speaker, "default", False
    if isinstance(voice, Path):
        return (voice, None, voice.stem, True) if voice.is_file() else (None, None, str(voice), False)
    text = str(voice).strip()
    if text.lower() in ("", "default", "builtin"):
        return None, builtin_speaker, "default", False
    candidate = Path(text)
    try:
        if candidate.is_file():
            return candidate, None, candidate.stem, True
    except OSError:
        pass
    return None, text, text, False


def _default_out_path() -> Path:
    """A throwaway WAV path under the OS temp dir, for `synthesize()` calls
    that don't pass `out_path` (the tab always passes one under the session
    temp tree)."""
    handle, name = tempfile.mkstemp(prefix="offline_ai_tts_", suffix=".wav")
    os.close(handle)
    return Path(name)
