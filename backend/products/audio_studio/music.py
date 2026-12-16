"""music.py -- ACE-Step music generation (Task 5.5).

`01_PROJECT_DESIGN.md` §5.3's music sentence in full -- ACE-Step covers:
text->music; text+lyrics->sung vocals; +reference voice (approximate); "your
own singing + generated backing" implemented as generate-instrumental-then-
mix-your-vocal; plus lyrics tags, duration control, reference audio, and the
iterative ops repaint / retake / edit / extend. This module is the ACE-Step
wrapper behind Audio Studio's Make Music tab, and it exposes the clean
internal API Atelier (Phase 6: Wedding custom songs, Dance Coach practice
music) imports:

    generate(prompt, lyrics=..., duration=..., ...) -> MusicResult   # .wav_path

**How it is served (`01_PROJECT_DESIGN.md` "How models are served").**
ACE-Step is an ``inprocess`` model (MODEL_TABLE key ``music``, engine
``music``, ~8.5GB): it loads directly in Python, NOT through llama-server or
ComfyUI, exactly like XTTS (`tts.py`). So the
loader/unloader pair below is registered with the Model Manager via
`register_inprocess()` (`register_with_manager`); acquiring ``music`` runs the
generator's `load()`; the service policy + one-product-at-a-time rule
guarantee nothing else is resident while it composes; Release VRAM / leaving
Audio Studio runs `unload()`.

**The three headline flows + the iterative ops.**
  * ``generate`` -- text->music (instrumental) or text+lyrics->sung vocals
    (structure tags like ``[verse]``/``[chorus]`` shape the singing), with an
    optional reference clip that steers the audio approximately (§5.3
    "+reference voice (approximate)").
  * the vocal MIX -- "your own singing + generated backing": the service
    generates an instrumental (`instrumental=True`), then `mix()` loudness-
    normalizes and sums the user's recorded/uploaded vocal over it at a chosen
    start offset (`audio_io.mix_wav_over_bed`, real pure-stdlib DSP).
  * ``retake`` (a fresh seed), ``repaint`` (regenerate just a time range --
    ACE-Step's ``repaint``, and its ``edit`` when the range gets new lyrics),
    and ``extend`` (append more music) all operate on a PRIOR result.

**Mock / real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2).** Behind the
`component_mode("music")` switch:

  * ``RealACEStep`` (written now, executed only in Phase 8): drives the
    ``acestep`` package's ``ACEStepPipeline`` on CUDA, dispatching each op to
    the pipeline's ``task`` ("text2music"/"retake"/"repaint"/"extend").
    Import-lazy so the sandbox never needs torch/acestep; a missing
    package/weights raises a clear `ACEStepModelMissingError`. The pipeline
    call parameters are pinned in `_ACE_CALL_PARAMS` and reconciled against the
    installed checkout in Phase 8 (docs/DEFERRED_VERIFICATION.md DV-207).
  * ``MockACEStep`` (the sandbox default): NO torch, NO weights. Generation
    writes a valid WAV whose pitch is derived deterministically from the
    prompt + lyrics + seed + op + reference clip, so different requests produce
    audibly different, reproducible output. Crucially the iterative ops do REAL
    audio manipulation: ``repaint`` splices a fresh tone into ONLY the
    ``[start,end)`` range of the prior clip (the rest is byte-identical), and
    ``extend`` appends fresh audio -- so a test (and a human listening to the
    demo) can hear that repaint changed only the region and extend lengthened
    the track. A sidecar JSON records exactly what was requested. So the WHOLE
    pipeline -- generation, retake/repaint/extend, the vocal mix, the
    Model-Manager lazy-load -- runs end to end in the sandbox; only real
    ACE-Step audio QUALITY (and decoding a COMPRESSED recorded vocal via
    ffmpeg) are Phase-8 ledger rows.

Both implementations honour the SAME `MusicGenerator` contract, frozen here so
Phase 8 is a config flip plus debugging, not a rewrite. All Python is
OS-agnostic (`pathlib`, no shell-outs in the shared paths) so it behaves
identically on the Linux sandbox and the Windows production box.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import tempfile
import threading
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from backend import clip_io, config, job_context, model_manager

from . import audio_io

log = logging.getLogger("offline_ai.audio_studio.music")

# What the page says when a song is cancelled (ACE-Step has no way to break off a render;
# measured on machine 3: 25 s for a 60 s song).
CANNOT_STOP = ("A song can't be broken off halfway, so the GPU stays busy until this one is "
               "finished: about 25 seconds for a one-minute song.")

# A generation progress callback: (fraction 0..1, phase label).
ProgressCb = Callable[[float, str], None]

# The iterative ops (mirror config.AUDIO_STUDIO_MUSIC_OP_*).
OP_GENERATE = config.AUDIO_STUDIO_MUSIC_OP_GENERATE   # "generate"
OP_RETAKE = config.AUDIO_STUDIO_MUSIC_OP_RETAKE       # "retake"
OP_REPAINT = config.AUDIO_STUDIO_MUSIC_OP_REPAINT     # "repaint"
OP_EXTEND = config.AUDIO_STUDIO_MUSIC_OP_EXTEND       # "extend"
_OPS = frozenset({OP_GENERATE, OP_RETAKE, OP_REPAINT, OP_EXTEND})

# WAV mime types the vocal-mix decode short-circuits (stdlib path, no ffmpeg).
_WAV_MIMES = frozenset({"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"})

# The largest seed value we assign (fits a signed 32-bit int, which ACE-Step's
# manual_seeds accepts, and keeps the mock's hashing cheap).
_MAX_SEED = 2_147_483_647


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class MusicError(RuntimeError):
    """Base class for everything this module raises."""


class ACEStepModelMissingError(MusicError):
    """The real ACE-Step package/weights are not installed/available. Only the
    REAL path raises this (Phase 8); the sandbox mock never needs them."""


class UnknownMusicOpError(MusicError, ValueError):
    """An op outside {generate, retake, repaint, extend}."""


class MusicSourceError(MusicError, ValueError):
    """An iterative op (retake/repaint/extend) referenced a source result that
    is missing or unusable (no source audio on disk). Mapped to a clean
    422/404 by the router."""


class MusicVocalDecodeError(MusicError):
    """The user vocal for the mix could not be decoded to WAV -- either a
    compressed clip with no ffmpeg/pydub available (Phase 8, DV-208) or a
    corrupt upload. Mapped to a clean 422 by the router."""


# ---------------------------------------------------------------------------
# Lyrics helpers (pure Python -- runs for real in the sandbox)
# ---------------------------------------------------------------------------

# Structure tags are bracketed markers like [verse] / [chorus] / [bridge]
# (Task 5.5 "structure tags like [verse]/[chorus]"). ACE-Step reads them to
# structure the sung vocals; here they are also surfaced on the result so the
# tab/tests can confirm the editor's tag hints flowed through.
_TAG_RE = re.compile(r"\[[^\[\]\n]{1,40}\]")


def has_lyrics(text: Optional[str]) -> bool:
    """True iff `text` carries speakable lyric content (any non-whitespace)."""
    return bool((text or "").strip())


def structure_tags(text: Optional[str]) -> List[str]:
    """The distinct structure tags present in `text`, normalized to lower-case
    and in first-seen order (e.g. `["[verse]", "[chorus]"]`). Empty for
    instrumental/tag-free lyrics."""
    seen: List[str] = []
    for match in _TAG_RE.findall(text or ""):
        tag = match.lower()
        if tag not in seen:
            seen.append(tag)
    return seen


def clamp_duration(duration_s: float) -> float:
    """Clamp a requested duration to the configured Make Music range."""
    return max(
        config.AUDIO_STUDIO_MUSIC_MIN_DURATION_S,
        min(config.AUDIO_STUDIO_MUSIC_MAX_DURATION_S, float(duration_s)),
    )


def resolve_seed(seed: Optional[int]) -> int:
    """Resolve a request seed to a concrete non-negative int (a random one when
    omitted), so a result always records the seed it used -- and so a retake
    with no explicit seed genuinely differs from the prior take."""
    if seed is None:
        return random.randint(0, _MAX_SEED)
    return int(seed) % (_MAX_SEED + 1)


# ---------------------------------------------------------------------------
# The render request + result (mock + real share them)
# ---------------------------------------------------------------------------


@dataclass
class MusicRequest:
    """One generation's full spec -- the single object the engine's `_render`
    receives, so both ops and both backends share one shape. The service builds
    it (resolving seed/duration, pointing `src_wav_path` at a prior result for
    the iterative ops); `render()` is the entry the background job calls."""

    op: str = OP_GENERATE
    prompt: str = ""
    lyrics: str = ""                     # "" => instrumental
    duration_s: float = config.AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S
    seed: int = 0
    instrumental: bool = False           # force no vocals (the mix bed)
    reference_audio_path: Optional[Path] = None
    # iterative-op inputs (retake/repaint/extend):
    src_wav_path: Optional[Path] = None
    src_duration_s: float = 0.0
    repaint_start_s: float = 0.0
    repaint_end_s: float = 0.0
    extend_s: float = 0.0
    # The seed and the length that the song behind this op was first asked for with, for a
    # later retake (KI-196). None: this request is the first.
    first_seed: Optional[int] = None
    asked_duration_s: Optional[float] = None

    def effective_lyrics(self) -> str:
        """The lyrics actually sung: none when `instrumental` is set (the mix
        bed / an explicit instrumental request), else the request's lyrics."""
        return "" if self.instrumental else (self.lyrics or "")

    def target_duration_s(self) -> float:
        """The output duration this op should produce: `duration_s` for a fresh
        generate/retake; the source length for a repaint; source + `extend_s`
        for an extend."""
        if self.op == OP_REPAINT:
            return self.src_duration_s or self.duration_s
        if self.op == OP_EXTEND:
            return (self.src_duration_s or self.duration_s) + max(0.0, self.extend_s)
        return self.duration_s


@dataclass
class MusicResult:
    """The output of one op: the WAV file + the facts the UI/tests/registry
    read. `wav_path` lives under a caller-chosen dir (the session temp tree for
    the tab; a temp file for the bare `generate()` API)."""

    wav_path: Path
    sample_rate: int
    duration_s: float
    backend: str          # "mock" | "real"
    op: str               # generate | retake | repaint | extend
    prompt: str
    lyrics: str           # the effective lyrics ("" for instrumental)
    instrumental: bool
    has_lyrics: bool
    seed: int
    structure_tags: List[str]
    reference: bool
    # What a retake of this song starts from: the seed it was first made with and the
    # length it was asked for, which the finished file misses by some milliseconds.
    first_seed: int = 0
    asked_duration_s: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "op": self.op,
            "prompt": self.prompt,
            "instrumental": self.instrumental,
            "has_lyrics": self.has_lyrics,
            "seed": self.seed,
            "structure_tags": list(self.structure_tags),
            "reference": self.reference,
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 2),
        }


@dataclass
class MixResult:
    """The output of one vocal mix (`audio_io.mix_wav_over_bed`): the mixed WAV
    + the facts the UI/tests read. Not an ACE-Step op -- pure DSP over a bed."""

    wav_path: Path
    sample_rate: int
    duration_s: float
    bed_source: str       # "generated" | "existing"
    offset_s: float
    vocal_gain_db: float
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> Dict[str, Any]:
        return {
            "bed_source": self.bed_source,
            "offset_s": round(self.offset_s, 2),
            "vocal_gain_db": round(self.vocal_gain_db, 2),
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 2),
        }


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# The generator contract (mock + real share it)
# ---------------------------------------------------------------------------


class MusicGenerator(ABC):
    """The frozen interface the Model Manager drives and the service calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `run` is the
    one operation -- it owns the progress/sidecar/logging orchestration so both
    backends share it, and delegates only the actual synthesis to `_render`.
    Thread-safety mirrors the TTS synthesizer: one generation runs at a time
    under the Model Manager's product lock, but `load()`/`unload()` can be
    called from Release VRAM on another thread, so the loaded flag is
    guarded."""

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
        """The engine's output sample rate. Mock uses the configured mock rate;
        the real path overrides this with the model's actual rate after load."""
        return config.AUDIO_STUDIO_MUSIC_MOCK_SAMPLE_RATE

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
    def _render(self, request: MusicRequest) -> Tuple[bytes, int]:
        """Synthesize `request` to a WAV blob, returning `(wav_bytes,
        sample_rate)`. Generate/retake produce a fresh clip; repaint/extend
        read `request.src_wav_path` and transform it."""

    # -- the one operation ----------------------------------------------------

    def run(
        self,
        request: MusicRequest,
        *,
        out_path: Path,
        on_progress: Optional[ProgressCb] = None,
    ) -> MusicResult:
        """Render `request` to `out_path`, returning a `MusicResult`. The Model
        Manager acquire already loaded us; `load()` is a defensive no-op so a
        direct call still works."""
        if request.op not in _OPS:
            raise UnknownMusicOpError(
                f"unknown music op '{request.op}' -- must be one of {sorted(_OPS)}"
            )
        if request.op in (OP_REPAINT, OP_EXTEND) and (
            request.src_wav_path is None or not Path(request.src_wav_path).is_file()
        ):
            raise MusicSourceError(
                f"the '{request.op}' op needs a prior result's audio, but none "
                f"was found -- generate a track first"
            )
        progress = on_progress or _noop_progress
        self.load()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        progress(0.05, f"Preparing {request.op}…")
        self._stage_pause()
        progress(0.35, self._phase_label(request))
        with job_context.uninterruptible("music", CANNOT_STOP):
            wav_bytes, sample_rate = self._render(request)
        self._stage_pause()
        progress(0.9, "Finalizing track…")
        out_path.write_bytes(wav_bytes)
        duration = audio_io.probe_wav_duration_s(wav_bytes)

        effective_lyrics = request.effective_lyrics()
        sung = has_lyrics(effective_lyrics)
        tags = structure_tags(effective_lyrics)
        self._write_sidecar(
            out_path,
            {
                "backend": self.backend,
                "op": request.op,
                "prompt": request.prompt,
                "instrumental": request.instrumental or not sung,
                "has_lyrics": sung,
                "structure_tags": tags,
                "seed": request.seed,
                "reference": request.reference_audio_path is not None,
                "duration_s": round(duration, 3),
                "sample_rate": sample_rate,
                "note": (
                    "mock ACE-Step -- placeholder tone keyed on prompt/lyrics/"
                    "seed/op (repaint splices only the range; extend appends); "
                    "audio quality is a Phase-8 ledger row "
                    "(docs/DEFERRED_VERIFICATION.md)"
                    if self.backend == "mock"
                    else "real ACE-Step generation"
                ),
            },
        )
        progress(1.0, "Done")
        log.info(
            "[%s music] %s -> %s (%.2fs @ %dHz, %s%s, seed=%s%s)",
            self.backend, request.op, out_path.name, duration, sample_rate,
            "sung" if sung else "instrumental",
            f", tags={tags}" if tags else "", request.seed,
            " (+ref)" if request.reference_audio_path is not None else "",
        )
        return MusicResult(
            wav_path=out_path,
            sample_rate=sample_rate,
            duration_s=duration,
            backend=self.backend,
            op=request.op,
            prompt=request.prompt,
            lyrics=effective_lyrics,
            instrumental=request.instrumental or not sung,
            has_lyrics=sung,
            seed=request.seed,
            structure_tags=tags,
            reference=request.reference_audio_path is not None,
            first_seed=request.seed if request.first_seed is None else request.first_seed,
            asked_duration_s=request.asked_duration_s or request.target_duration_s(),
        )

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _phase_label(request: MusicRequest) -> str:
        if request.op == OP_RETAKE:
            return "Retaking (new seed)…"
        if request.op == OP_REPAINT:
            return f"Repainting {request.repaint_start_s:.0f}–{request.repaint_end_s:.0f}s…"
        if request.op == OP_EXTEND:
            return f"Extending +{request.extend_s:.0f}s…"
        return "Composing music…"

    def _stage_pause(self) -> None:
        """A small artificial per-stage pause so a MOCK sandbox generation
        visibly advances its progress bar (no-op in pytest / real mode)."""
        if self.backend != "mock":
            return
        delay = getattr(config, "AUDIO_STUDIO_MUSIC_MOCK_STAGE_DELAY_S", 0.0)
        if delay and delay > 0:
            import time

            time.sleep(delay)

    @staticmethod
    def _write_sidecar(out_path: Path, payload: Dict[str, Any]) -> None:
        import json

        try:
            out_path.with_suffix(".json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            log.debug("music sidecar write skipped for %s", out_path, exc_info=True)


# ---------------------------------------------------------------------------
# Mock generator (sandbox / component_mode("music") == "mock")
# ---------------------------------------------------------------------------
# Deterministic placeholder audio. The whole point of the mock is that the same
# request always yields the same audio AND that prompt / lyrics / seed / op each
# shift the pitch, so a test (and a human listening to the demo) can tell an
# instrumental from a sung track, one seed's retake from another, and can hear
# that a repaint changed ONLY its range while extend genuinely lengthened the
# clip.


def _stable_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


class MockACEStep(MusicGenerator):
    """Sandbox stand-in for ACE-Step. No torch, no weights, no GPU. Generation
    emits a tone whose frequency encodes -- deterministically and reproducibly
    -- the prompt (the "key"), the seed (variation within the key), whether the
    track is sung, and any reference clip. Repaint splices a fresh tone into
    ONLY the requested range of the prior clip; extend appends fresh audio. So
    different prompt / seed / op => audibly different output, and repaint/extend
    genuinely transform the prior audio -- which the tests assert."""

    backend = "mock"

    def _do_load(self) -> None:
        spec = config.MODEL_TABLE[config.AUDIO_STUDIO_MUSIC_KEY]
        log.info(
            "[mock music] 'loaded' %s (no real weights in mock mode; est ~%.1fGB "
            "reserved on the meter)", spec.model_id, spec.vram_gb,
        )

    def _do_unload(self) -> None:
        log.info("[mock music] 'unloaded'")

    # -- the deterministic tone key -------------------------------------------

    def _ref_signature(self, request: MusicRequest) -> str:
        if request.reference_audio_path is None:
            return ""
        try:
            data = Path(request.reference_audio_path).read_bytes()
        except OSError:
            data = str(request.reference_audio_path).encode("utf-8")
        return "ref:" + hashlib.sha1(data).hexdigest()[:12]

    def _frequency(self, request: MusicRequest, *, salt: str = "") -> float:
        """The tone's centre frequency. The prompt sets a wide 'key' (so two
        different prompts rarely collide); the seed varies pitch within the key
        (so a retake audibly differs); a sung track sits a fixed step above its
        instrumental (so lyrics are audible); a reference clip nudges it (proves
        the clip flowed through); a per-op salt separates a repaint's patch tone
        from the surrounding audio."""
        prompt_key = 180.0 + (_stable_int("music:" + (request.prompt or "")) % 420)
        seed_shift = _stable_int("seed:" + str(request.seed)) % 60      # 0..59 Hz
        lyric_shift = 45.0 if has_lyrics(request.effective_lyrics()) else 0.0
        # A reference clip shifts the tone by a large, guaranteed-audible amount
        # (so the "+reference voice (approximate)" path is observable even
        # through the mock's period-quantized tone), plus a per-clip nudge.
        ref_shift = (120.0 + _stable_int(self._ref_signature(request)) % 40) if request.reference_audio_path else 0.0
        salt_shift = (_stable_int("salt:" + salt) % 33) + 30 if salt else 0.0
        return prompt_key + seed_shift + lyric_shift + ref_shift + salt_shift

    def _read_src_mono(self, request: MusicRequest, sample_rate: int) -> bytes:
        """The prior result's audio as mono PCM16 at `sample_rate` (repaint/
        extend transform this)."""
        try:
            data = Path(request.src_wav_path).read_bytes()
        except OSError as exc:
            raise MusicSourceError(f"could not read the source track: {exc}") from exc
        frames, src_rate = audio_io.read_wav_mono_pcm16(data)
        if src_rate != sample_rate:
            frames = audio_io.resample_pcm16_mono(frames, src_rate, sample_rate)
        return frames

    def _render(self, request: MusicRequest) -> Tuple[bytes, int]:
        sample_rate = int(config.AUDIO_STUDIO_MUSIC_MOCK_SAMPLE_RATE)

        if request.op == OP_REPAINT:
            src = self._read_src_mono(request, sample_rate)
            start = max(0.0, request.repaint_start_s)
            end = max(start, request.repaint_end_s)
            patch = audio_io.tone_pcm16(
                end - start, freq_hz=self._frequency(request, salt="repaint"),
                sample_rate=sample_rate,
            )
            out = audio_io.splice_pcm16(src, sample_rate, start_s=start, end_s=end, insert=patch)
            return audio_io.pcm16_to_wav_bytes(out, sample_rate), sample_rate

        if request.op == OP_EXTEND:
            src = self._read_src_mono(request, sample_rate)
            tail = audio_io.tone_pcm16(
                max(0.0, request.extend_s), freq_hz=self._frequency(request, salt="extend"),
                sample_rate=sample_rate,
            )
            return audio_io.pcm16_to_wav_bytes(src + tail, sample_rate), sample_rate

        # generate / retake -- a fresh clip of the requested duration.
        frames = audio_io.tone_pcm16(
            clamp_duration(request.duration_s),
            freq_hz=self._frequency(request),
            sample_rate=sample_rate,
        )
        return audio_io.pcm16_to_wav_bytes(frames, sample_rate), sample_rate


# ---------------------------------------------------------------------------
# Real generator (written now, executed in Phase 8)
# ---------------------------------------------------------------------------

# The ACE-Step pipeline `__call__` parameters this driver sets, pinned from the
# ACE-Step repo (ace-step/ACE-Step, acestep/pipeline_ace_step.py) so Phase-8
# reconciliation is a diff against ONE list, not a code hunt (DV-207). Op ->
# `task`: generate="text2music", retake="retake", repaint="repaint" (also
# ACE-Step's "edit" when the range carries new lyrics), extend="extend".
_ACE_CALL_PARAMS = (
    "task", "prompt", "lyrics", "audio_duration", "infer_step",
    "guidance_scale", "manual_seeds", "retake_seeds", "retake_variance",
    "repaint_start", "repaint_end", "src_audio_path",
    "ref_audio_input", "ref_audio_strength", "audio2audio_enable",
    "format", "save_path",
)


def _resolve_device_id() -> int:  # pragma: no cover - real path, Phase 8
    return int(config.AUDIO_STUDIO_ACE_DEVICE_ID)


def as_pcm16_wav(data: bytes) -> bytes:
    """`data` as a 16-bit PCM WAV, channels and rate kept. ACE-Step writes its
    song with `torchaudio.save` (torchcodec since torchaudio 2.9), which gives
    16-bit PCM for a `.wav`; a float or 24-bit WAV, which the stdlib `wave`
    reader behind the vocal mix and MP3 export rejects (KI-053), is converted
    with soundfile (a coqui-tts and ACE-Step dependency). A 16-bit WAV is
    returned as is."""
    if _is_pcm16_wav(data):
        return data
    import io as _io

    import soundfile

    samples, sample_rate = soundfile.read(_io.BytesIO(data), dtype="float32", always_2d=True)
    buffer = _io.BytesIO()
    soundfile.write(buffer, samples.clip(-1.0, 1.0), sample_rate, subtype="PCM_16", format="WAV")
    return buffer.getvalue()


_ACE_RATE = 44100
_ACE_FRAME = 512 * 8  # samples in one step of ACE-Step's song


def fit_reference(path: Path, duration_s: float, out_path: Path) -> Path:
    """Write the reference clip at exactly the length of the song: a longer one is cut, a
    shorter one repeated, each time faded into itself. ACE-Step makes the song as long as
    the reference, whatever length was asked for (KI-196)."""
    import numpy as np

    try:
        clip_io.run_ffmpeg([
            "-y", "-i", str(path), "-map", "0:a:0", "-ar", str(_ACE_RATE), "-ac", "2",
            "-c:a", "pcm_s16le", str(out_path),
        ], what="Reading the reference clip")
        with wave.open(str(out_path), "rb") as source:
            clip = np.frombuffer(source.readframes(source.getnframes()), np.int16)
    except (clip_io.ClipError, wave.Error, EOFError, OSError) as exc:
        raise MusicSourceError(f"The reference clip couldn't be used. {exc}") from exc
    clip = clip.reshape(-1, 2).astype(np.float32)
    wanted = max(1, int(duration_s * _ACE_RATE / _ACE_FRAME)) * _ACE_FRAME
    if not len(clip):
        raise MusicSourceError("The reference clip has no sound in it.")
    fade = min(_ACE_RATE, len(clip) // 4)
    up = np.sqrt(np.linspace(0.0, 1.0, fade, dtype=np.float32))[:, None]
    song = clip
    while len(song) < wanted:
        joined = song[len(song) - fade:] * up[::-1] + clip[:fade] * up
        song = np.concatenate([song[: len(song) - fade], joined, clip[fade:]])
    with wave.open(str(out_path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(_ACE_RATE)
        out.writeframes(song[:wanted].clip(-32768, 32767).astype("<i2").tobytes())
    return out_path


class RealACEStep(MusicGenerator):
    """The real ACE-Step path via the ``acestep`` package's ``ACEStepPipeline``.
    Import-lazy so the sandbox never needs torch/acestep; blind-authored from
    the pipeline's documented interface and reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md DV-207). A missing package/weights raises a
    clear `ACEStepModelMissingError`.

    The pipeline is stateful across a run but keyed only by its loaded
    checkpoint, so one instance serves every op; each `_render` dispatches on
    `request.op` to the pipeline's `task`."""

    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._pipeline = None
        self._sample_rate = config.AUDIO_STUDIO_MUSIC_SAMPLE_RATE

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        try:
            import torch  # noqa: F401
            from acestep.pipeline_ace_step import ACEStepPipeline
        except Exception as exc:  # noqa: BLE001
            raise ACEStepModelMissingError(
                "ACE-Step is not installed. Install the `acestep` package + a "
                "torch CUDA build and fetch the weights (scripts/download_all.py) "
                "before flipping COMPONENT_MODE['music'] to 'real'. Underlying "
                f"error: {exc}"
            ) from exc
        checkpoint_dir = config.AUDIO_STUDIO_ACE_CHECKPOINT_DIR
        if not Path(checkpoint_dir).exists():
            raise ACEStepModelMissingError(
                f"ACE-Step checkpoint dir '{checkpoint_dir}' is missing -- fetch "
                f"the weights (scripts/download_all.py) first."
            )
        try:
            self._pipeline = ACEStepPipeline(
                checkpoint_dir=checkpoint_dir,
                device_id=_resolve_device_id(),
                dtype=config.AUDIO_STUDIO_ACE_DTYPE,
                torch_compile=bool(config.AUDIO_STUDIO_ACE_TORCH_COMPILE),
                cpu_offload=bool(config.AUDIO_STUDIO_ACE_CPU_OFFLOAD),
            )
        except Exception as exc:  # noqa: BLE001
            raise ACEStepModelMissingError(
                f"could not load ACE-Step from '{checkpoint_dir}': {exc}"
            ) from exc
        log.info("ACE-Step loaded (checkpoint=%s, dtype=%s, device_id=%s)",
                 checkpoint_dir, config.AUDIO_STUDIO_ACE_DTYPE, _resolve_device_id())

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        self._pipeline = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            log.debug("torch cache clear on ACE-Step unload skipped", exc_info=True)
        log.info("ACE-Step unloaded")

    def _build_kwargs(self, request: MusicRequest, save_path: str) -> Dict[str, Any]:
        """Map a `MusicRequest` to the `ACEStepPipeline.__call__` kwargs for its
        op. Only the fields relevant to the op are set; the pipeline's own
        defaults cover the rest (all keys are in `_ACE_CALL_PARAMS`)."""
        kwargs: Dict[str, Any] = {
            "prompt": request.prompt,
            "lyrics": request.effective_lyrics(),
            "infer_step": int(config.AUDIO_STUDIO_ACE_INFER_STEPS),
            "guidance_scale": float(config.AUDIO_STUDIO_ACE_GUIDANCE_SCALE),
            "manual_seeds": [int(request.seed)],
            "audio_duration": float(request.target_duration_s()),
            "format": "wav",
            "save_path": save_path,
        }
        if request.reference_audio_path is not None:
            kwargs["audio2audio_enable"] = True
            kwargs["ref_audio_input"] = str(request.reference_audio_path)  # `_render` fits its length
            kwargs["ref_audio_strength"] = float(config.AUDIO_STUDIO_ACE_REF_AUDIO_STRENGTH)
        if request.op == OP_GENERATE:
            kwargs["task"] = "text2music"
        elif request.op == OP_RETAKE:
            # KI-196: ACE-Step makes the song again from its first seed and mixes in the new
            # one. It refuses the finished audio here, and with one seed in both places (or
            # another length) it would be a different song.
            kwargs["task"] = "retake"
            if request.first_seed is not None:
                kwargs["manual_seeds"] = [int(request.first_seed)]
            kwargs["retake_seeds"] = [int(request.seed)]
            kwargs["retake_variance"] = float(config.AUDIO_STUDIO_ACE_RETAKE_VARIANCE)
        elif request.op == OP_REPAINT:
            kwargs["task"] = "repaint"
            kwargs["src_audio_path"] = str(request.src_wav_path) if request.src_wav_path else None
            kwargs["repaint_start"] = float(request.repaint_start_s)
            kwargs["repaint_end"] = float(request.repaint_end_s)
        elif request.op == OP_EXTEND:
            # Extend == repaint the region BEYOND the source's original end, so
            # the pipeline paints fresh audio onto the tail (ACE-Step's extend).
            kwargs["task"] = "extend"
            kwargs["src_audio_path"] = str(request.src_wav_path) if request.src_wav_path else None
            kwargs["repaint_start"] = float(request.src_duration_s)
            kwargs["repaint_end"] = float(request.src_duration_s + max(0.0, request.extend_s))
        return kwargs

    def _render(self, request: MusicRequest) -> Tuple[bytes, int]:
        handle, tmp_name = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        tmp_path = Path(tmp_name)
        fitted = tmp_path.with_suffix(".ref.wav")
        try:
            if request.reference_audio_path is not None:
                fit_reference(request.reference_audio_path, request.target_duration_s(), fitted)
                request = replace(request, reference_audio_path=fitted)
            kwargs = self._build_kwargs(request, str(tmp_path))
            outputs = self._pipeline(**kwargs)
            produced = self._first_output_path(outputs, tmp_path)
            if produced is None or not Path(produced).is_file():
                raise ACEStepModelMissingError(
                    f"ACE-Step produced no audio for op '{request.op}'"
                )
            data = as_pcm16_wav(Path(produced).read_bytes())  # KI-053
            try:
                import io as _io

                with wave.open(_io.BytesIO(data), "rb") as wav_file:
                    self._sample_rate = wav_file.getframerate() or self._sample_rate
            except Exception:  # noqa: BLE001
                log.debug("could not read ACE-Step output rate -- keeping %d", self._sample_rate)
            return data, self._sample_rate
        finally:
            for leftover in (tmp_path, fitted):
                leftover.unlink(missing_ok=True)

    @staticmethod
    def _first_output_path(outputs: Any, fallback: Path) -> Optional[str]:  # pragma: no cover - real path, Phase 8
        """ACE-Step returns a list of produced file paths (+ a metadata dict);
        pull the first audio path, falling back to the save_path we passed."""
        if isinstance(outputs, (list, tuple)):
            for item in outputs:
                if isinstance(item, str) and item.lower().endswith((".wav", ".ogg", ".flac", ".mp3")):
                    return item
        if isinstance(outputs, str):
            return outputs
        return str(fallback) if fallback.is_file() else None


# ---------------------------------------------------------------------------
# Generator registry + Model-Manager integration
# ---------------------------------------------------------------------------

_generator: Optional[MusicGenerator] = None
_guard = threading.Lock()


def build_generator() -> MusicGenerator:
    """Construct the mock or real generator per `component_mode('music')`.
    (Public so a Phase-8 check / a test can build one directly.)"""
    return RealACEStep() if config.component_mode("music") == "real" else MockACEStep()


def get_generator() -> MusicGenerator:
    """The app-wide generator (created lazily, thread-safe)."""
    global _generator
    with _guard:
        if _generator is None:
            _generator = build_generator()
        return _generator


def reset_generator() -> None:
    """Drop the cached generator (tests use this to flip modes cleanly)."""
    global _generator
    with _guard:
        if _generator is not None:
            try:
                _generator.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_generator: unload failed (ignored)", exc_info=True)
        _generator = None


def register_with_manager(manager) -> None:
    """Register the music engine's in-process loader/unloader pair with the
    Model Manager (mirrors `tts.register_with_manager`). Idempotent."""
    manager.register_inprocess(
        config.AUDIO_STUDIO_MUSIC_KEY,
        loader=lambda spec: get_generator().load(),
        unloader=lambda spec: get_generator().unload(),
    )


def acquire(manager, product_id: Optional[str] = None) -> dict:
    """Make the ACE-Step model resident for `product_id` through the Model
    Manager (service policy; the one-product-at-a-time rule unloads any other
    PRODUCT's models first). Also SWAPS out whatever OTHER Audio Studio engine
    is resident under this product (`tts.acquire_engine()`'s cross-engine
    sibling -- every Audio Studio tab shares ONE product id, so a
    Music-after-TTS/Transcribe/Convert switch needs this on top of the
    ordinary one-product-at-a-time rule). Returns the post-acquire status."""
    product_id = product_id or config.AUDIO_STUDIO_MUSIC_PRODUCT_ID
    register_with_manager(manager)
    target_key = config.AUDIO_STUDIO_MUSIC_KEY
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings_resident = loaded & (set(config.AUDIO_STUDIO_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and siblings_resident:
        log.info(
            "Audio Studio: swapping engine -- unloading %s before loading "
            "'%s' (load one at a time, §5.5)",
            sorted(siblings_resident), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


# ---------------------------------------------------------------------------
# The render / generate / mix APIs
# ---------------------------------------------------------------------------


def render(
    request: MusicRequest, *, out_path: Path, on_progress: Optional[ProgressCb] = None
) -> MusicResult:
    """Render `request` with an ALREADY-ACQUIRED engine (the service acquires in
    its request handler for early failure reporting, then calls this from the
    background job)."""
    return get_generator().run(request, out_path=out_path, on_progress=on_progress)


def generate(
    prompt: str,
    *,
    lyrics: Optional[str] = None,
    duration: Optional[float] = None,
    seed: Optional[int] = None,
    reference_audio: Optional[Union[str, Path]] = None,
    instrumental: bool = False,
    out_path: Optional[Union[str, Path]] = None,
    product_id: Optional[str] = None,
    on_progress: Optional[ProgressCb] = None,
    manager=None,
) -> MusicResult:
    """THE clean internal API (Task 5.5 deliverable; the phase-exit "stable
    internal API" Phase 6 imports). Turn a prompt (+ optional lyrics) into a
    ready-to-play WAV and return a `MusicResult` (its `.wav_path` is the file).

    Atelier's Wedding + Dance Coach import this in Phase 6:

        from backend.products.audio_studio import music
        result = music.generate("gentle acoustic wedding ballad", duration=40)
        result = music.generate("driving 120bpm practice beat", instrumental=True,
                                 product_id="atelier")

    Loading is handled here (through the Model Manager under `product_id`, which
    the one-product-at-a-time rule uses to unload the VLM etc. first), so
    callers just get a result back."""
    if not (prompt or "").strip() and not has_lyrics(lyrics):
        raise MusicError("a prompt (or lyrics) is required to generate music")
    manager = manager or model_manager.get_manager()
    acquire(manager, product_id)
    request = MusicRequest(
        op=OP_GENERATE,
        prompt=(prompt or "").strip(),
        lyrics=(lyrics or ""),
        duration_s=clamp_duration(duration if duration is not None else config.AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S),
        seed=resolve_seed(seed),
        instrumental=bool(instrumental),
        reference_audio_path=Path(reference_audio) if reference_audio else None,
    )
    target = Path(out_path) if out_path is not None else _default_out_path()
    return render(request, out_path=target, on_progress=on_progress)


def mix(
    bed_wav_bytes: bytes,
    vocal_bytes: bytes,
    vocal_mime: str,
    *,
    out_path: Path,
    offset_s: float = 0.0,
    vocal_gain_db: float = 0.0,
    bed_source: str = "generated",
    on_progress: Optional[ProgressCb] = None,
) -> MixResult:
    """Mix a user vocal over a bed (an instrumental WAV) -- the "your own
    singing + generated backing" flow (§5.3). Decodes the vocal to WAV (the
    ffmpeg touchpoint for compressed clips; a WAV upload takes the stdlib
    path), then loudness-normalizes + sums both stems at `offset_s` via
    `audio_io.mix_wav_over_bed`. Pure DSP -- loads no model."""
    progress = on_progress or _noop_progress
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    progress(0.2, "Decoding your vocal…")
    vocal_wav = _decode_vocal_to_wav_bytes(vocal_bytes, vocal_mime)
    progress(0.55, "Loudness-matching + mixing…")
    mixed_wav, sample_rate, duration = audio_io.mix_wav_over_bed(
        bed_wav_bytes,
        vocal_wav,
        offset_s=max(0.0, min(config.AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S, float(offset_s))),
        target_dbfs=config.AUDIO_STUDIO_MUSIC_MIX_TARGET_DBFS,
        vocal_gain_db=max(
            -config.AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB,
            min(config.AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB, float(vocal_gain_db)),
        ),
        bed_duck_db=config.AUDIO_STUDIO_MUSIC_MIX_BED_DUCK_DB,
        max_boost_db=config.AUDIO_STUDIO_MUSIC_MIX_MAX_NORMALIZE_BOOST_DB,
    )
    progress(0.9, "Writing the mix…")
    out_path.write_bytes(mixed_wav)
    log.info(
        "[music mix] bed=%s + vocal(%s) @ +%.2fs -> %s (%.2fs @ %dHz)",
        bed_source, vocal_mime, offset_s, out_path.name, duration, sample_rate,
    )
    progress(1.0, "Done")
    return MixResult(
        wav_path=out_path,
        sample_rate=sample_rate,
        duration_s=duration,
        bed_source=bed_source,
        offset_s=offset_s,
        vocal_gain_db=vocal_gain_db,
    )


def _decode_vocal_to_wav_bytes(data: bytes, mime: str) -> bytes:
    """Decode the user vocal to WAV bytes. A WAV upload (by mime OR RIFF header)
    takes the pure-stdlib path and mixes in the sandbox for real; a COMPRESSED
    clip (webm/opus/mp3/m4a/ogg -- what the browser recorder produces) needs
    ffmpeg via pydub, the ONE Phase-8 touchpoint of the mix (DV-208)."""
    if not data:
        raise MusicVocalDecodeError("the vocal recording/upload is empty")
    base = (mime or "").split(";", 1)[0].strip().lower()
    if base in _WAV_MIMES or (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        if _is_pcm16_wav(data):
            return data
        # KI-053: a 24-bit, 32-bit or float WAV, which the stdlib reader rejects.
        return _decode_compressed_to_wav(data, mime or "audio/wav")
    return _decode_compressed_to_wav(data, mime)


def _is_pcm16_wav(data: bytes) -> bool:
    """True for a WAV the stdlib `wave` reader takes as 16-bit PCM."""
    import io as _io

    try:
        with wave.open(_io.BytesIO(data), "rb") as wav_file:
            return wav_file.getsampwidth() == 2
    except (wave.Error, EOFError, ValueError):
        return False  # e.g. a float WAV (format 3), which `wave` refuses


def _decode_compressed_to_wav(data: bytes, mime: str) -> bytes:  # pragma: no cover - ffmpeg path, Phase 8
    """Decode a compressed vocal (webm/opus/mp3/...) to WAV via pydub + ffmpeg.
    Import-lazy so the sandbox never needs pydub/ffmpeg; a clear, actionable
    error when they are absent (upload a .wav instead, which needs neither)."""
    try:
        import io as _io

        from pydub import AudioSegment
    except Exception as exc:  # noqa: BLE001
        raise MusicVocalDecodeError(
            f"the recorded vocal is a compressed clip ({mime or 'unknown'}) -- "
            f"mixing it needs ffmpeg + pydub to decode it to WAV first (install "
            f"on the production machine; docs/DEFERRED_VERIFICATION.md DV-208). "
            f"For now, upload a .wav vocal, which mixes with no extra dependency."
        ) from exc
    try:
        segment = AudioSegment.from_file(_io.BytesIO(data))
        buffer = _io.BytesIO()
        segment.set_channels(1).set_sample_width(2).export(buffer, format="wav")  # 16-bit PCM (KI-053)
        return buffer.getvalue()
    except Exception as exc:  # noqa: BLE001
        raise MusicVocalDecodeError(f"could not decode the recorded vocal: {exc}") from exc


def _default_out_path() -> Path:
    """A throwaway WAV path under the OS temp dir, for `generate()` calls that
    don't pass `out_path` (the tab always passes one under the session temp
    tree)."""
    handle, name = tempfile.mkstemp(prefix="offline_ai_music_", suffix=".wav")
    os.close(handle)
    return Path(name)
