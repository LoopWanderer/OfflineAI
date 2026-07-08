"""voice_convert.py -- RVC voice / singing conversion + train-a-voice (Task 5.4).

`01_PROJECT_DESIGN.md` §5.2/§5.3/§5.4 (RVC; "Speech / Singing toggle;
use-pretrained or train-a-voice (downloadable voice model)") and
`02_DEVELOPMENT_PLAN.md`'s risk row **"singing pitch (RMVPE + tuned index)"**.
This module wraps the RVC project (RVC-Project/Retrieval-based-Voice-Conversion-
WebUI) offline behind the Convert Voice tab. It owns three concerns:

1. **Conversion** -- a source recording/upload + a target voice model
   (`.pth` + optional `.index`) -> converted audio. The **Speech/Singing
   toggle** switches the whole pitch-extraction PROFILE (config
   `AUDIO_STUDIO_CONVERT_PROFILES`): RMVPE for singing with a *tuned, higher*
   index rate (the risk row this task exists for), RMVPE for speech with a
   lighter index rate. The request's transpose + index-rate sliders override
   the profile defaults per call. Served IN-PROCESS via the Model Manager
   (`voice_conversion` row, ~4GB, service policy) -- exactly like XTTS
   (`tts.py`) and whisper.

2. **The voice-model LIBRARY** -- a shared `voice_models/` folder holding
   bundled/pretrained models, user-imported ones, and this trainer's output.
   `list_voice_models()` feeds the Convert picker + the download endpoints;
   `voice_model_path()` resolves an id to its `.pth` STRICTLY inside the store
   (no traversal). Mirrors Image Studio's shared `loras/` store: it survives
   session wipes BY DESIGN (a voice model is a durable, downloadable artifact
   -- the training DATASET is what gets wiped).

3. **train-a-voice** -- orchestrates RVC training on a user dataset (10+ min of
   clean audio recommended) as a **long-running exclusive-GPU job**, the SAME
   pattern as the Phase-2 FluxGym trainer (`subject_train.py`): the Model
   Manager's `voice_train` row is acquired EXCLUSIVELY (nothing else can load
   for the duration), RVC's multi-step pipeline (preprocess -> f0/feature
   extraction -> train -> index) runs as subprocess step(s) whose stdout is
   parsed into the pollable job (phase / epoch / loss + a bounded loss curve),
   and the produced `.pth` + `.index` are published to the library as a
   downloadable voice model. The registered in-process unloader aborts the
   subprocess, so **Release VRAM is a real abort switch**; the run is
   deliberately NOT under the idle policy, so the ~5-min service sweep can
   never kill an overnight job.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §2/§5), all behind
`config.component_mode("rvc")`:

  * **CONVERSION** -- `RealRVC` (written now, executed in Phase 8) drives RVC's
    `VC` inference class (`infer/modules/vc/modules.py`: `get_vc` + `vc_single`,
    signature confirmed from the repo and pinned in `_vc_single_kwargs`),
    import-lazy so the sandbox never needs torch/RVC; a missing package/weights
    raises a clear `RVCModelMissingError`. `MockRVC` (the sandbox default)
    writes a valid WAV whose pitch is derived deterministically from the source
    clip + target model + the resolved profile + transpose (so different
    voices / modes / transposes produce audibly different, reproducible output)
    plus a sidecar recording exactly what was requested -- so profile
    selection, model resolution, the Model-Manager lazy-load, and the whole
    tab flow run end to end here; only audio QUALITY is a Phase-8 ledger row.
  * **TRAINING** -- the engine touchpoint is the subprocess pipeline.
    `build_commands()` picks it: **real** -> the RVC preprocess/extract/train
    commands (`docs/RVC_SETUP.md`, first executed in Phase 8); **mock** ->
    `scripts/mock_rvc_train.py` run with THIS interpreter -- a real subprocess
    emitting RVC-shaped log lines and writing a valid minimal `.pth` + `.index`
    -- so launch, parsing, cancellation, the exclusive lock, and store plumbing
    run for real here. Jobs live in a module-level registry AS WELL AS the
    ephemeral session store, so a session wipe (leaving the page) never orphans
    an overnight run.

OS-agnostic: pathlib everywhere, `Popen` text mode with explicit utf-8, no
`shell=True`, forward-slash paths (valid on Windows too). Both mock and real
honour the same contracts, frozen here so Phase 8 is a config flip plus
debugging, not a rewrite.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from backend import config, model_manager

from . import audio_io
from . import jobs as audio_jobs

log = logging.getLogger("offline_ai.audio_studio.voice_convert")

# A conversion progress callback is `(fraction 0..1, phase label) -> None`
# (passed as `on_progress`); typed loosely (`on_progress=None`) so callers need
# no shared type import, mirroring tts.py's ProgressCb usage at the call sites.

# Filesystem-safe id/name helpers shared with the training + library code
# (same shape as subject_train's, so a voice-model id behaves like a LoRA id).
_SLUG_SAFE = re.compile(r"[^a-z0-9]+")
_MODEL_ID_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Extensions the training dataset builder writes decoded clips under (RVC's
# preprocess reads any of these from the dataset folder via ffmpeg/soundfile).
_DATASET_EXT_BY_MIME: Dict[str, str] = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VoiceConvertError(RuntimeError):
    """Base class for everything this module raises."""


class RVCModelMissingError(VoiceConvertError):
    """The real RVC package/weights are not installed/available. Only the REAL
    path raises this (Phase 8); the sandbox mock never needs them."""


class UnknownVoiceModelError(KeyError):
    """A voice-model id that does not resolve to a `.pth` inside the store."""


class NoVoiceModelError(VoiceConvertError):
    """Conversion was requested with no resolvable target voice model (the
    library is empty). Mapped to a clean 422 by the router -- the user must
    import a pretrained voice or train one first."""


class InvalidVoiceModelFileError(VoiceConvertError):
    """An uploaded voice-model file failed validation (empty / not a plausible
    torch `.pth` or FAISS `.index`). Mapped to a 422."""


class VoiceModelTooLargeError(VoiceConvertError):
    """An uploaded voice-model file exceeds the configured size cap (413)."""


class TrainingError(VoiceConvertError):
    """A trainer-orchestration failure (missing RVC files in real mode, no
    output produced, ...) -- surfaced on the job / as a readable HTTP error."""


class TrainingBusyError(TrainingError):
    """A second training run was requested while one is active. One run at a
    time -- it holds the whole GPU (surfaced by the service as 409)."""


def slugify(name: str) -> str:
    """A filesystem-safe stem from a voice model's display name."""
    slug = _SLUG_SAFE.sub("-", (name or "").strip().lower()).strip("-")[:24]
    return slug or "voice"


# ===========================================================================
# The Speech/Singing pitch-extraction profile
# ===========================================================================


@dataclass
class ConvertProfile:
    """The resolved pitch-extraction settings for one conversion. The
    Speech/Singing toggle picks the base profile (`config.
    AUDIO_STUDIO_CONVERT_PROFILES`); the request's transpose + index-rate
    sliders override `transpose` / `index_rate`."""

    mode: str            # "speech" | "singing"
    f0_method: str       # "rmvpe" for both by default; singing REQUIRES it
    index_rate: float    # tuned higher for singing (the risk row)
    protect: float
    filter_radius: int
    rms_mix_rate: float
    resample_sr: int
    transpose: int       # semitones (f0_up_key)

    def to_public(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "f0_method": self.f0_method,
            "index_rate": round(self.index_rate, 3),
            "protect": self.protect,
            "filter_radius": self.filter_radius,
            "rms_mix_rate": self.rms_mix_rate,
            "resample_sr": self.resample_sr,
            "transpose": self.transpose,
        }


def resolve_profile(
    mode: str, *, transpose: int = 0, index_rate: Optional[float] = None
) -> ConvertProfile:
    """Resolve the Speech/Singing toggle to a full `ConvertProfile`. `mode`
    outside {speech, singing} falls back to speech. `transpose` is clamped to
    the configured semitone range; `index_rate` (when given) overrides the
    profile default, clamped to 0..1 -- otherwise the profile's tuned default
    applies (0.75 for singing per "RMVPE + tuned index", 0.5 for speech)."""
    key = mode if mode in config.AUDIO_STUDIO_CONVERT_PROFILES else config.AUDIO_STUDIO_CONVERT_MODE_SPEECH
    base = config.AUDIO_STUDIO_CONVERT_PROFILES[key]
    clamped_transpose = max(
        config.AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE,
        min(config.AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE, int(transpose)),
    )
    rate = base["index_rate"] if index_rate is None else max(0.0, min(1.0, float(index_rate)))
    return ConvertProfile(
        mode=key,
        f0_method=str(base["f0_method"]),
        index_rate=float(rate),
        protect=float(base["protect"]),
        filter_radius=int(base["filter_radius"]),
        rms_mix_rate=float(base["rms_mix_rate"]),
        resample_sr=int(base["resample_sr"]),
        transpose=clamped_transpose,
    )


# ===========================================================================
# The voice-model library (shared store: bundled + imported + trained)
# ===========================================================================


def voice_models_dir() -> Path:
    return Path(config.AUDIO_STUDIO_VOICE_MODELS_DIR)


def voice_model_path(model_id: str) -> Path:
    """Resolve a voice-model id to its `.pth` file STRICTLY inside the store
    (no traversal: the id must be a plain basename stem and the resolved path
    must stay under the store). Raises `UnknownVoiceModelError` otherwise."""
    if not model_id or not _MODEL_ID_SAFE.match(model_id) or ".." in model_id:
        raise UnknownVoiceModelError(f"invalid voice-model id {model_id!r}")
    store = voice_models_dir().resolve()
    path = (store / f"{model_id}.pth").resolve()
    if path.parent != store or not path.is_file():
        raise UnknownVoiceModelError(f"no voice model named {model_id!r} in the store")
    return path


def voice_model_index_path(model_id: str) -> Optional[Path]:
    """The `.index` file for a voice model if present (None otherwise --
    conversion works without a retrieval index, just with `index_rate` having
    no effect). Same traversal guard as `voice_model_path`."""
    if not model_id or not _MODEL_ID_SAFE.match(model_id) or ".." in model_id:
        return None
    store = voice_models_dir().resolve()
    path = (store / f"{model_id}.index").resolve()
    if path.parent == store and path.is_file():
        return path
    return None


def voice_model_sidecar(model_id: str) -> Dict[str, Any]:
    """The JSON sidecar for a stored voice model ({} when absent -- e.g. a
    `.pth` dropped in manually via the filesystem import path)."""
    sidecar = voice_models_dir() / f"{model_id}.json"
    if not sidecar.is_file():
        return {}
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("unreadable voice-model sidecar %s (ignored)", sidecar.name)
        return {}


def list_voice_models() -> List[Dict[str, Any]]:
    """Every `.pth` in the shared store (newest first) with its sidecar
    metadata folded in -- the Convert picker's data and the download listing.
    A `.pth` dropped in manually (docs/RVC_SETUP.md) lists fine with
    defaults."""
    store = voice_models_dir()
    if not store.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for path in sorted(store.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True):
        model_id = path.stem
        if not _MODEL_ID_SAFE.match(model_id):
            continue
        meta = voice_model_sidecar(model_id)
        index_path = voice_model_index_path(model_id)
        entries.append(
            {
                "id": model_id,
                "label": meta.get("label") or model_id,
                "mode": meta.get("mode"),
                "source": meta.get("source"),
                "sample_rate": meta.get("sample_rate"),
                "has_index": index_path is not None,
                "filename": path.name,
                "size_bytes": path.stat().st_size,
            }
        )
    return entries


def resolve_voice_model(model_id: Optional[str]) -> str:
    """Resolve the requested voice-model id to a concrete id in the store.
    Omitted/blank -> the newest model in the library (a sensible default so a
    one-model library "just works"); an unknown id -> `UnknownVoiceModelError`;
    an empty library -> `NoVoiceModelError`."""
    wanted = (model_id or "").strip()
    if wanted:
        voice_model_path(wanted)  # validates existence + traversal
        return wanted
    models = list_voice_models()
    if not models:
        raise NoVoiceModelError(
            "no target voice model available -- import a pretrained voice or "
            "train one first (the Convert Voice picker is empty)"
        )
    return models[0]["id"]


def _looks_like_torch_pth(data: bytes) -> bool:
    """Best-effort sniff that `data` is a torch `.pth` checkpoint WITHOUT
    importing torch: modern torch saves a ZIP archive (``PK\\x03\\x04``); the
    legacy format is a pickle stream (starts with the pickle PROTO opcode
    ``\\x80`` followed by a protocol byte 2-5). Good enough to reject an empty
    file or an obvious non-model; real torch.load happens in Phase 8."""
    if len(data) < 8:
        return False
    if data[:4] == b"PK\x03\x04":  # zip (torch>=1.6 default)
        return True
    if data[0] == 0x80 and data[1] in (2, 3, 4, 5):  # pickle protocol
        return True
    return False


def _publish_voice_model(
    pth_src: Path,
    model_id: str,
    sidecar: Dict[str, Any],
    *,
    index_src: Optional[Path] = None,
) -> Path:
    """Move a finished `.pth` (+ optional `.index`) into the shared store and
    write its JSON sidecar. Returns the stored `.pth` path."""
    store = voice_models_dir()
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"{model_id}.pth"
    _move(pth_src, target)
    if index_src is not None and Path(index_src).is_file():
        _move(Path(index_src), store / f"{model_id}.index")
    (store / f"{model_id}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return target


def _move(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def publish_uploaded_voice_model(
    pth_bytes: bytes,
    *,
    name: str,
    index_bytes: Optional[bytes] = None,
    mode: Optional[str] = None,
    max_bytes: int,
) -> Dict[str, Any]:
    """Validate + publish an uploaded voice model (`.pth` + optional `.index`)
    into the shared store -- the "user-imported models" half of the library
    (`01_PROJECT_DESIGN.md` §5.4). Validated (a torch-`.pth` header sniff + a
    size cap), then written exactly like a trained model: immediately visible
    in `list_voice_models()`, the Convert picker, and the download endpoints.
    Returns the stored entry's public dict."""
    if not pth_bytes:
        raise InvalidVoiceModelFileError("the uploaded .pth is empty")
    if len(pth_bytes) > max_bytes:
        raise VoiceModelTooLargeError(
            f"the uploaded .pth is {len(pth_bytes)} bytes, over the "
            f"{max_bytes // (1024 * 1024)}MB import cap"
        )
    if index_bytes is not None and len(index_bytes) > max_bytes:
        raise VoiceModelTooLargeError(
            f"the uploaded .index is {len(index_bytes)} bytes, over the "
            f"{max_bytes // (1024 * 1024)}MB import cap"
        )
    if not _looks_like_torch_pth(pth_bytes):
        raise InvalidVoiceModelFileError(
            "that file is not a recognizable RVC `.pth` (expected a torch "
            "checkpoint -- a ZIP or pickle stream). Upload the `.pth` an RVC "
            "training produced (or this app's trainer)."
        )
    model_id = f"{slugify(name)}-{hashlib.sha1(pth_bytes).hexdigest()[:6]}"
    store = voice_models_dir()
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{model_id}.pth").write_bytes(pth_bytes)
    if index_bytes:
        (store / f"{model_id}.index").write_bytes(index_bytes)
    sidecar = {
        "id": model_id,
        "label": name.strip() or model_id,
        "mode": mode,
        "source": "imported",
        "sample_rate": config.AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG,
        "has_index": bool(index_bytes),
        "imported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (store / f"{model_id}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    log.info("audio_studio: imported voice model '%s' (%d bytes%s)",
             model_id, len(pth_bytes), " + index" if index_bytes else "")
    entry = next((e for e in list_voice_models() if e["id"] == model_id), None)
    return entry or {"id": model_id, "label": sidecar["label"]}


# ===========================================================================
# The conversion result + the converter contract (mock + real share it)
# ===========================================================================


@dataclass
class ConversionResult:
    """The output of one conversion: the WAV file + the facts the UI/tests
    read."""

    wav_path: Path
    sample_rate: int
    duration_s: float
    backend: str          # "mock" | "real"
    profile: ConvertProfile
    voice_model_id: str
    voice_model_label: str
    has_index: bool
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "voice_model_id": self.voice_model_id,
            "voice_model_label": self.voice_model_label,
            "has_index": self.has_index,
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 2),
            "profile": self.profile.to_public(),
        }


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class VoiceConverter(ABC):
    """The frozen interface the Model Manager drives and the service calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `convert` is
    the one operation. Thread-safety mirrors the TTS synthesizer: one
    conversion runs at a time under the Model Manager's product lock, but
    `load()`/`unload()` can be called from Release VRAM on another thread, so
    the loaded flag is guarded."""

    backend: str = "?"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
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
    def _convert_to_wav(
        self, source_path: Path, *, pth_path: Path, index_path: Optional[Path], profile: ConvertProfile
    ) -> Tuple[bytes, int]:
        """Convert `source_path` through the voice model, returning
        `(wav_bytes, sample_rate)` -- mono PCM16 at the model's rate."""

    # -- the one operation ----------------------------------------------------

    def convert(
        self,
        source_path: Path,
        *,
        model_id: str,
        profile: ConvertProfile,
        out_path: Path,
        on_progress=None,
    ) -> ConversionResult:
        """Convert `source_path` to the target voice, writing the result WAV to
        `out_path`. The Model-Manager acquire already loaded us; `load()` is a
        defensive no-op so a direct call still works."""
        progress = on_progress or _noop_progress
        self.load()
        source_path = Path(source_path)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        pth_path = voice_model_path(model_id)  # revalidates existence + traversal
        index_path = voice_model_index_path(model_id)
        label = voice_model_sidecar(model_id).get("label") or model_id

        progress(0.15, f"Extracting pitch ({profile.f0_method})…")
        wav_bytes, sample_rate = self._convert_to_wav(
            source_path, pth_path=pth_path, index_path=index_path, profile=profile
        )
        progress(0.9, "Writing converted audio…")
        out_path.write_bytes(wav_bytes)
        duration = audio_io.probe_wav_duration_s(wav_bytes)

        _write_sidecar(
            out_path,
            {
                "backend": self.backend,
                "voice_model_id": model_id,
                "voice_model_label": label,
                "has_index": index_path is not None,
                "sample_rate": sample_rate,
                "duration_s": round(duration, 3),
                "profile": profile.to_public(),
                "note": (
                    "mock converter -- placeholder tone keyed on source clip / target "
                    "model / profile / transpose; audio quality is a Phase-8 ledger row "
                    "(docs/DEFERRED_VERIFICATION.md)"
                    if self.backend == "mock"
                    else "real RVC conversion"
                ),
            },
        )
        progress(1.0, "Done")
        log.info(
            "[%s rvc] converted %s -> %s (%.2fs @ %dHz, model=%s, mode=%s, "
            "f0=%s, index_rate=%.2f, transpose=%+d%s)",
            self.backend, source_path.name, out_path.name, duration, sample_rate,
            model_id, profile.mode, profile.f0_method, profile.index_rate,
            profile.transpose, " (+index)" if index_path is not None else "",
        )
        return ConversionResult(
            wav_path=out_path,
            sample_rate=sample_rate,
            duration_s=duration,
            backend=self.backend,
            profile=profile,
            voice_model_id=model_id,
            voice_model_label=label,
            has_index=index_path is not None,
        )


def _write_sidecar(out_path: Path, payload: Dict[str, Any]) -> None:
    try:
        out_path.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        log.debug("voice-convert sidecar write skipped for %s", out_path, exc_info=True)


# ---------------------------------------------------------------------------
# Mock converter (sandbox / component_mode("rvc") == "mock")
# ---------------------------------------------------------------------------


def _stable_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def _mock_tone_wav(duration_s: float, freq_hz: float, sample_rate: int) -> bytes:
    """A valid mono 16-bit PCM WAV of a sine tone, built by tiling ONE
    precomputed period (fast + deterministic), so even a long mock conversion
    is cheap. Mirrors tts._mock_tone_wav."""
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


class MockRVC(VoiceConverter):
    """Sandbox stand-in for RVC conversion. No torch, no weights, no GPU. The
    output tone's PITCH encodes -- deterministically and reproducibly -- the
    target voice model, the resolved profile (so Speech vs Singing differ), and
    the transpose (a real 2^(n/12) semitone shift, so the slider audibly
    moves the pitch), while its length matches the source clip and its
    frequency is nudged by the source clip's bytes (proving the source flows
    through). Different model / mode / transpose => audibly different output,
    which the tests assert."""

    backend = "mock"

    def _do_load(self) -> None:
        spec = config.MODEL_TABLE[config.AUDIO_STUDIO_CONVERT_KEY]
        log.info(
            "[mock rvc] 'loaded' %s (no real weights in mock mode; est ~%.1fGB "
            "reserved on the meter)", spec.model_id, spec.vram_gb,
        )

    def _do_unload(self) -> None:
        log.info("[mock rvc] 'unloaded'")

    def _convert_to_wav(
        self, source_path: Path, *, pth_path: Path, index_path: Optional[Path], profile: ConvertProfile
    ) -> Tuple[bytes, int]:
        try:
            source_bytes = source_path.read_bytes()
        except OSError:
            source_bytes = str(source_path).encode("utf-8")
        # The target voice's "pitch centre" keyed on the model (a wide, prime-ish
        # spread so two different models rarely land on the same tone period).
        voice_base = 140.0 + (_stable_int("model:" + pth_path.stem) % 521)
        # The profile component is tied DIRECTLY to the index rate (not a hash),
        # so Speech (0.5 -> +50 Hz) and Singing (0.75 -> +75 Hz) ALWAYS produce a
        # distinct tone -- the Speech/Singing toggle is audibly observable, and
        # so is a moved index-rate slider.
        index_component = round(profile.index_rate * 100)
        # The source clip nudges it (proves the clip flowed through).
        source_shift = _stable_int("src:" + hashlib.sha1(source_bytes).hexdigest()) % 37
        # The transpose is a REAL semitone shift on the centre frequency.
        freq = (voice_base + index_component + source_shift) * (2.0 ** (profile.transpose / 12.0))
        sample_rate = int(config.AUDIO_STUDIO_CONVERT_MOCK_SAMPLE_RATE)
        source_duration = audio_io.probe_wav_duration_s(source_bytes)
        duration = source_duration if source_duration > 0 else config.AUDIO_STUDIO_MOCK_MIN_DURATION_S * 3
        duration = max(
            config.AUDIO_STUDIO_MOCK_MIN_DURATION_S,
            min(config.AUDIO_STUDIO_MOCK_MAX_DURATION_S, duration),
        )
        self._stage_pause()
        return _mock_tone_wav(duration, freq, sample_rate), sample_rate

    def _stage_pause(self) -> None:
        """A small artificial pause so a MOCK sandbox conversion visibly
        advances its progress bar (no-op in pytest / real mode)."""
        delay = getattr(config, "AUDIO_STUDIO_CONVERT_MOCK_STAGE_DELAY_S", 0.0)
        if delay and delay > 0:
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Real converter (written now, executed in Phase 8)
# ---------------------------------------------------------------------------

# The exact `vc_single` keyword order confirmed from the RVC repo
# (infer/modules/vc/modules.py). Pinned here so Phase-8 reconciliation is a
# diff against ONE list, not a code hunt.
_VC_SINGLE_PARAMS = (
    "sid", "input_audio_path", "f0_up_key", "f0_file", "f0_method",
    "file_index", "file_index2", "index_rate", "filter_radius",
    "resample_sr", "rms_mix_rate", "protect",
)


class RealRVC(VoiceConverter):
    """The real RVC conversion path via the repo's `VC` inference class
    (`infer/modules/vc/modules.py`). Import-lazy so the sandbox never needs
    torch/RVC; blind-authored from the confirmed `get_vc`/`vc_single`
    interface and reconciled in Phase 8 (docs/DEFERRED_VERIFICATION.md). A
    missing package/weights raises a clear `RVCModelMissingError`.

    RVC's `VC` is stateful: `get_vc(model_stem)` swaps in the target `.pth`.
    We (re)call it per conversion because the target voice can change between
    calls; the HuBERT + RMVPE assets loaded at `_do_load` stay resident."""

    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._vc = None
        self._config = None

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        rvc_dir = Path(config.AUDIO_STUDIO_RVC_DIR)
        missing = _rvc_conversion_missing()
        if missing:
            raise RVCModelMissingError(
                "RVC is not installed/complete -- missing: " + "; ".join(missing)
                + ". See docs/RVC_SETUP.md for the offline install steps."
            )
        # RVC imports resolve relative to its repo root + its assets env vars.
        if str(rvc_dir) not in sys.path:
            sys.path.insert(0, str(rvc_dir))
        os.environ.setdefault("weight_root", str(voice_models_dir()))
        os.environ.setdefault("index_root", str(voice_models_dir()))
        os.environ.setdefault("rmvpe_root", str(Path(config.AUDIO_STUDIO_RVC_RMVPE_PATH).parent))
        os.environ.setdefault("hubert_path", str(config.AUDIO_STUDIO_RVC_HUBERT_PATH))
        try:
            from configs.config import Config  # RVC's config object (is_half/device)
            from infer.modules.vc.modules import VC

            cfg = Config()
            cfg.device = config.AUDIO_STUDIO_RVC_DEVICE
            cfg.is_half = bool(config.AUDIO_STUDIO_RVC_IS_HALF)
            self._config = cfg
            self._vc = VC(cfg)
        except Exception as exc:  # noqa: BLE001
            raise RVCModelMissingError(
                f"could not initialise RVC's VC engine: {exc}"
            ) from exc
        log.info("RVC conversion engine loaded (device=%s, is_half=%s)",
                 config.AUDIO_STUDIO_RVC_DEVICE, config.AUDIO_STUDIO_RVC_IS_HALF)

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        self._vc = None
        self._config = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            log.debug("torch cache clear on RVC unload skipped", exc_info=True)
        log.info("RVC conversion engine unloaded")

    def _convert_to_wav(  # pragma: no cover - real path, Phase 8
        self, source_path: Path, *, pth_path: Path, index_path: Optional[Path], profile: ConvertProfile
    ) -> Tuple[bytes, int]:
        import numpy as np

        # get_vc swaps the target model in (RVC keys models by the .pth stem
        # under weight_root, which we pointed at the library above).
        self._vc.get_vc(pth_path.name)
        kwargs = {
            "sid": config.AUDIO_STUDIO_CONVERT_SPEAKER_ID,
            "input_audio_path": str(source_path),
            "f0_up_key": profile.transpose,
            "f0_file": None,
            "f0_method": profile.f0_method,
            "file_index": str(index_path) if index_path is not None else "",
            "file_index2": "",
            "index_rate": profile.index_rate,
            "filter_radius": profile.filter_radius,
            "resample_sr": profile.resample_sr,
            "rms_mix_rate": profile.rms_mix_rate,
            "protect": profile.protect,
        }
        # vc_single returns (info_message, (sample_rate, waveform_int16)).
        info, audio_opt = self._vc.vc_single(**kwargs)
        if audio_opt is None:
            raise RVCModelMissingError(f"RVC returned no audio: {info}")
        sample_rate, waveform = audio_opt
        pcm = np.asarray(waveform)
        if pcm.dtype != np.int16:
            pcm = np.clip(pcm, -1.0, 1.0)
            pcm = (pcm * 32767.0).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(sample_rate))
            wav_file.writeframes(pcm.tobytes())
        return buffer.getvalue(), int(sample_rate)


def _rvc_conversion_missing() -> List[str]:  # pragma: no cover - real check, Phase 8
    """The RVC files conversion needs present (real mode). Returns the list of
    missing pieces (empty == OK) for a readable preflight error."""
    required = {
        "RVC repo (AUDIO_STUDIO_RVC_DIR)": config.AUDIO_STUDIO_RVC_DIR,
        "HuBERT (AUDIO_STUDIO_RVC_HUBERT_PATH)": config.AUDIO_STUDIO_RVC_HUBERT_PATH,
        "RMVPE (AUDIO_STUDIO_RVC_RMVPE_PATH)": config.AUDIO_STUDIO_RVC_RMVPE_PATH,
    }
    return [label for label, path in required.items() if not Path(path).exists()]


# ---------------------------------------------------------------------------
# Converter registry + Model-Manager integration (conversion)
# ---------------------------------------------------------------------------

_converter: Optional[VoiceConverter] = None
_converter_guard = threading.Lock()


def build_converter() -> VoiceConverter:
    """Construct the mock or real converter per `component_mode('rvc')`.
    (Public so a Phase-8 check / a test can build one directly.)"""
    return RealRVC() if config.component_mode("rvc") == "real" else MockRVC()


def get_converter() -> VoiceConverter:
    """The app-wide converter (created lazily, thread-safe)."""
    global _converter
    with _converter_guard:
        if _converter is None:
            _converter = build_converter()
        return _converter


def reset_converter() -> None:
    """Drop the cached converter (tests use this to flip modes cleanly)."""
    global _converter
    with _converter_guard:
        if _converter is not None:
            try:
                _converter.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_converter: unload failed (ignored)", exc_info=True)
        _converter = None


def register_with_manager(manager) -> None:
    """Register the conversion engine's in-process loader/unloader pair with
    the Model Manager (mirrors `tts.register_with_manager`). Idempotent."""
    manager.register_inprocess(
        config.AUDIO_STUDIO_CONVERT_KEY,
        loader=lambda spec: get_converter().load(),
        unloader=lambda spec: get_converter().unload(),
    )


def acquire_conversion(manager, product_id: Optional[str] = None) -> dict:
    """Make the RVC conversion model resident for `product_id` through the
    Model Manager (service policy; the one-product-at-a-time rule unloads any
    other PRODUCT's models first). Also SWAPS out whatever OTHER Audio Studio
    engine is resident under this product (`tts.acquire_engine()`'s
    cross-engine sibling -- every Audio Studio tab shares ONE product id, so a
    Convert-after-TTS/Transcribe switch needs this on top of the ordinary
    one-product-at-a-time rule). Returns the post-acquire status."""
    product_id = product_id or config.AUDIO_STUDIO_CONVERT_PRODUCT_ID
    register_with_manager(manager)
    target_key = config.AUDIO_STUDIO_CONVERT_KEY
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings_resident = loaded & (set(config.AUDIO_STUDIO_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and siblings_resident:
        log.info(
            "Audio Studio: swapping engine -- unloading %s before loading "
            "'%s' (load one at a time, §5.4)",
            sorted(siblings_resident), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def convert(
    source_path: Path,
    *,
    mode: str,
    model_id: str,
    transpose: int = 0,
    index_rate: Optional[float] = None,
    out_path: Path,
    on_progress=None,
) -> ConversionResult:
    """Convert `source_path` with an ALREADY-ACQUIRED engine (the service
    acquires in its request handler for early failure reporting, then calls
    this from the background job). Resolves the Speech/Singing profile and
    delegates to the converter."""
    profile = resolve_profile(mode, transpose=transpose, index_rate=index_rate)
    resolved_id = resolve_voice_model(model_id)
    return get_converter().convert(
        source_path,
        model_id=resolved_id,
        profile=profile,
        out_path=out_path,
        on_progress=on_progress,
    )


# ===========================================================================
# train-a-voice: the RVC training pipeline (real) vs the sandbox mock
# ===========================================================================


def resolve_preset() -> Dict[str, Any]:
    """The single RVC training preset (config documents the epoch/batch/sr
    choices for a good voice on <=10 min of clean audio)."""
    return dict(config.AUDIO_STUDIO_TRAIN_PRESET)


@dataclass
class TrainStep:
    """One subprocess step of the RVC training pipeline (preprocess / extract /
    train / index). The worker runs these in order, parsing each one's stdout
    into the pollable job."""

    label: str
    command: List[str]


# ---------------------------------------------------------------------------
# Dataset build
# ---------------------------------------------------------------------------


def build_dataset(dataset_dir: Path, clips: List[Tuple[bytes, str]]) -> int:
    """Write the RVC training dataset folder: one `clip_NNN.<ext>` per uploaded
    clip (RVC's preprocess slices + resamples every audio file it finds in the
    folder). Returns the clip count."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for index, (data, mime) in enumerate(clips):
        ext = _DATASET_EXT_BY_MIME.get((mime or "").split(";", 1)[0].strip().lower(), ".wav")
        (dataset_dir / f"clip_{index:03d}{ext}").write_bytes(data)
    return len(clips)


def dataset_minutes(clips: List[Tuple[bytes, str]]) -> float:
    """Best-effort total minutes of the dataset (WAV clips probe exactly;
    compressed clips can't be probed without ffmpeg, so they count as 0 here --
    the figure is a shown estimate, not a gate). Lets the UI/job report whether
    the ~10-min recommendation is met."""
    total_s = 0.0
    for data, _mime in clips:
        total_s += audio_io.probe_wav_duration_s(data)
    return total_s / 60.0


# ---------------------------------------------------------------------------
# The training command(s): the real RVC pipeline vs the sandbox mock
# ---------------------------------------------------------------------------


def build_real_commands(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[TrainStep]:
    """The REAL RVC training pipeline, run headless with RVC's own venv --
    exactly the sequence the RVC WebUI drives, blind-authored from the repo +
    docs/RVC_SETUP.md and reconciled against the pinned checkout in Phase 8
    (DV rows). Four subprocess steps against `run_dir` as the experiment dir:

      1. **preprocess** -- slice + resample the dataset to the model rate
         (`infer/modules/train/preprocess.py`);
      2. **extract f0** -- RMVPE pitch per slice
         (`infer/modules/train/extract/extract_f0_rmvpe.py`);
      3. **extract features** -- HuBERT content features per slice
         (`infer/modules/train/extract_feature_print.py`);
      4. **train** -- fine-tune the pretrained f0 base for `total_epochs`
         (`infer/modules/train/train.py`), writing `<output_name>.pth`.

    The FAISS `.index` is built in-process from the extracted features after
    step 4 (RVC's own approach -- see `_build_index_real`), so it is NOT a
    subprocess step here.
    """
    rvc_dir = Path(config.AUDIO_STUDIO_RVC_DIR)
    py = str(config.AUDIO_STUDIO_RVC_PYTHON_EXE)
    exp = str(run_dir)
    sr_tag = str(preset.get("sample_rate", "40k"))
    sr_hz = {"32k": "32000", "40k": "40000", "48k": "48000"}.get(sr_tag, "40000")
    version = str(preset.get("version", "v2"))
    is_half = "True" if config.AUDIO_STUDIO_RVC_IS_HALF else "False"
    dataset_dir = str(run_dir / "dataset")
    pretrained_g = str(Path(config.AUDIO_STUDIO_RVC_PRETRAINED_DIR) / f"f0G{sr_tag}.pth")
    pretrained_d = str(Path(config.AUDIO_STUDIO_RVC_PRETRAINED_DIR) / f"f0D{sr_tag}.pth")
    return [
        TrainStep(
            "preprocess",
            [py, str(rvc_dir / "infer" / "modules" / "train" / "preprocess.py"),
             dataset_dir, sr_hz, "4", exp, "False", "3.7"],
        ),
        TrainStep(
            "extract_f0",
            [py, str(rvc_dir / "infer" / "modules" / "train" / "extract" / "extract_f0_rmvpe.py"),
             "1", "0", "0", exp, is_half],
        ),
        TrainStep(
            "extract_feature",
            [py, str(rvc_dir / "infer" / "modules" / "train" / "extract_feature_print.py"),
             config.AUDIO_STUDIO_RVC_DEVICE, "1", "0", "0", exp, version, is_half],
        ),
        TrainStep(
            "train",
            [py, str(rvc_dir / "infer" / "modules" / "train" / "train.py"),
             "-e", output_name, "-sr", sr_tag, "-f0", "1",
             "-bs", str(int(preset["batch_size"])),
             "-te", str(int(preset["total_epochs"])),
             "-se", str(int(preset["save_every_epoch"]) or int(preset["total_epochs"])),
             "-pg", pretrained_g, "-pd", pretrained_d,
             "-l", "0", "-c", "0", "-sw", "1", "-v", version],
        ),
    ]


def build_mock_commands(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[TrainStep]:
    """The sandbox pipeline: two steps against `scripts/mock_rvc_train.py` run
    with THIS interpreter -- a REAL subprocess whose output shape mirrors RVC's,
    so the multi-step launch/parse/cancel/collect machinery is the true code
    path. Step 1 emits preprocess + feature/f0 lines; step 2 emits per-epoch
    training + index lines and writes the `.pth` + `.index`."""
    script = str(config.AUDIO_STUDIO_RVC_MOCK_SCRIPT)
    outputs = run_dir / "outputs"
    common = [
        sys.executable, script,
        "--exp-dir", str(run_dir),
        "--output-name", output_name,
        "--step-delay", str(config.AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S),
    ]
    return [
        TrainStep("preprocess_extract", common + ["--phase", "preprocess_extract"]),
        TrainStep(
            "train_index",
            common + [
                "--phase", "train_index",
                "--epochs", str(int(preset["total_epochs"])),
                "--steps-per-epoch", str(config.AUDIO_STUDIO_RVC_MOCK_STEPS_PER_EPOCH),
                "--output-pth", str(outputs / f"{output_name}.pth"),
                "--output-index", str(outputs / f"{output_name}.index"),
            ],
        ),
    ]


def build_commands(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[TrainStep]:
    if config.component_mode("rvc") == "real":
        return build_real_commands(run_dir, preset, output_name)
    return build_mock_commands(run_dir, preset, output_name)


# ---------------------------------------------------------------------------
# RVC stdout parsing (pure functions -- unit-tested directly)
# ---------------------------------------------------------------------------

# RVC train.py logs epochs like:  INFO:<exp>:====> Epoch: 12
_EPOCH_RE = re.compile(r"====>\s*Epoch:\s*(\d+)")
# ...and per-step / per-epoch loss (mirrored by the mock):  loss_gen=3.14  /  avr_loss=0.42
_LOSS_RE = re.compile(r"(?:avr_loss|loss_g(?:en)?)\s*[=:]\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")
# The mock's explicit progress marker inside a phase:  progress 3/80
_PROGRESS_RE = re.compile(r"\bprogress\s+(\d+)\s*/\s*(\d+)")

# Setup-phase markers -> the human phase label. Matches RVC's own log lines
# (and the mock's, which mirror them) case-insensitively.
_PHASE_MARKERS: Tuple[Tuple[str, str], ...] = (
    ("start preprocess", "Preprocessing the dataset…"),
    ("end preprocess", "Extracting pitch + features…"),
    ("extract f0", "Extracting pitch (RMVPE)…"),
    ("extract feature", "Extracting HuBERT features…"),
    ("all-feature", "Extracting HuBERT features…"),
    ("training is started", "Training…"),
    ("training started", "Training…"),
    ("building index", "Building the retrieval index…"),
    ("adding index", "Building the retrieval index…"),
    ("saving final ckpt", "Saving the voice model…"),
    ("saving ckpt", "Saving the voice model…"),
)


def parse_progress_line(line: str) -> Dict[str, Any]:
    """Parse one trainer stdout line into progress facts. Returns any of:
    `epoch` (+ optional `loss`), `step`/`total_steps`, or `phase` -- empty
    dict for a line carrying none. Pure (no state), so the exact regexes real
    RVC output must satisfy are pinned by unit tests."""
    facts: Dict[str, Any] = {}
    epoch = _EPOCH_RE.search(line)
    if epoch:
        facts["epoch"] = int(epoch.group(1))
        loss = _LOSS_RE.search(line)
        if loss:
            facts["loss"] = float(loss.group(1))
        return facts
    progress = _PROGRESS_RE.search(line)
    if progress:
        facts["step"] = int(progress.group(1))
        facts["total_steps"] = int(progress.group(2))
        loss = _LOSS_RE.search(line)
        if loss:
            facts["loss"] = float(loss.group(1))
        return facts
    lowered = line.lower()
    for marker, label in _PHASE_MARKERS:
        if marker in lowered:
            facts["phase"] = label
            break
    return facts


def append_loss(history: List[List[float]], step: float, loss: float) -> List[List[float]]:
    """Append one [step, loss] sample, thinning (every 2nd point dropped) past
    `AUDIO_STUDIO_TRAIN_LOSS_POINTS` so a long run's poll payload stays bounded
    while the curve keeps its shape. Mirrors subject_train.append_loss."""
    history.append([float(step), float(loss)])
    cap = max(16, int(config.AUDIO_STUDIO_TRAIN_LOSS_POINTS))
    if len(history) > cap:
        del history[::2]
    return history


# ---------------------------------------------------------------------------
# The real FAISS index build (in-process after training) -- Phase 8
# ---------------------------------------------------------------------------


def _build_index_real(run_dir: Path, index_out: Path) -> bool:  # pragma: no cover - real, Phase 8
    """Build the RVC retrieval `.index` from the HuBERT features step 3
    extracted (RVC builds this in-process, not via a CLI). Import-lazy
    (numpy + faiss); blind-authored from RVC's `train_index` and reconciled in
    Phase 8. Returns True on success; a failure logs + returns False so the
    model still publishes WITHOUT an index (conversion works index-free)."""
    try:
        import faiss
        import numpy as np
    except Exception:  # noqa: BLE001
        log.warning("faiss/numpy unavailable -- publishing the voice model without a .index")
        return False
    version = str(config.AUDIO_STUDIO_RVC_VERSION)
    feature_dir = run_dir / ("3_feature768" if version == "v2" else "3_feature256")
    npys = sorted(feature_dir.glob("*.npy"))
    if not npys:
        log.warning("no extracted features in %s -- no .index built", feature_dir)
        return False
    try:
        big_npy = np.concatenate([np.load(str(p)) for p in npys], axis=0)
        n_ivf = min(int(16 * math.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39 or 1)
        index = faiss.index_factory(big_npy.shape[1], f"IVF{max(1, n_ivf)},Flat")
        index.train(big_npy)
        index.add(big_npy)
        index_out.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_out))
        return True
    except Exception:  # noqa: BLE001
        log.exception("building the RVC .index failed -- publishing without one")
        return False


# ---------------------------------------------------------------------------
# The run registry (survives session wipes; feeds cancel/status/poll-fallback)
# ---------------------------------------------------------------------------


@dataclass
class TrainingRun:
    """One training run's live state: the pollable job plus everything the
    worker/cancel/unloader need. Lives in the module registry, NOT (only) the
    ephemeral session -- leaving the page must not orphan an overnight run."""

    job: "audio_jobs.AudioJob"
    name: str
    mode: str                       # "speech" | "singing" (the voice's intended use)
    clips: List[Tuple[bytes, str]]
    preset: Dict[str, Any]
    model_id: str
    run_dir: Path
    proc: Optional[subprocess.Popen] = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    log_tail: Deque[str] = field(default_factory=lambda: deque(maxlen=80))


_runs: "OrderedDict[str, TrainingRun]" = OrderedDict()
_runs_lock = threading.Lock()
_MAX_REMEMBERED_RUNS = 5


def create_run(
    job: "audio_jobs.AudioJob",
    *,
    name: str,
    mode: str,
    clips: List[Tuple[bytes, str]],
) -> TrainingRun:
    """Register a new run (atomically enforcing one-at-a-time -- a second
    concurrent request gets `TrainingBusyError` before anything is acquired or
    written). The heavy work happens later in `run_training`."""
    preset = resolve_preset()
    model_id = f"{slugify(name)}-{job.id.split('-')[-1][:6]}"
    run = TrainingRun(
        job=job,
        name=name,
        mode=mode if mode in config.AUDIO_STUDIO_CONVERT_PROFILES else config.AUDIO_STUDIO_CONVERT_MODE_SPEECH,
        clips=clips,
        preset=preset,
        model_id=model_id,
        run_dir=Path(config.AUDIO_STUDIO_TRAIN_RUNS_DIR) / job.id,
    )
    with _runs_lock:
        active = next((r for r in _runs.values() if not r.job.is_terminal), None)
        if active is not None:
            raise TrainingBusyError(
                f"a voice-training run ({active.job.id}, '{active.name}') is "
                f"already in progress -- it holds the whole GPU; wait for it to "
                f"finish or cancel it first"
            )
        _runs[job.id] = run
        while len(_runs) > _MAX_REMEMBERED_RUNS:
            oldest = next(iter(_runs))
            if oldest == job.id:
                break
            del _runs[oldest]
    return run


def get_training_job(job_id: str) -> Optional["audio_jobs.AudioJob"]:
    """Registry lookup for the shared poll's fallback: training jobs stay
    pollable even after a session wipe dropped them from the session store."""
    with _runs_lock:
        run = _runs.get(job_id)
        return run.job if run else None


def current_run() -> Optional[TrainingRun]:
    """The active run if any, else the most recent remembered one (feeds
    `GET /convert/train/status` so a reopened page can re-attach)."""
    with _runs_lock:
        runs = list(_runs.values())
    for run in runs:
        if not run.job.is_terminal:
            return run
    return runs[-1] if runs else None


def is_training_active() -> bool:
    run = current_run()
    return run is not None and not run.job.is_terminal


def cancel_training(job_id: Optional[str] = None, *, reason: str = "cancelled") -> bool:
    """Abort the active run (the Cancel button, and the Model-Manager unloader
    behind Release VRAM). Terminates the subprocess; the worker thread notices
    and finishes the bookkeeping. True iff a live run was signalled."""
    with _runs_lock:
        run = _runs.get(job_id) if job_id else None
        if run is None:
            run = next((r for r in _runs.values() if not r.job.is_terminal), None)
    if run is None or run.job.is_terminal:
        return False
    run.cancel_requested.set()
    proc = run.proc
    if proc is not None and proc.poll() is None:
        log.info("voice training %s: terminating trainer subprocess (%s)", run.job.id, reason)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("voice training %s: trainer ignored terminate -- killing", run.job.id)
            proc.kill()
    return True


# ---------------------------------------------------------------------------
# Model-Manager registration (the exclusive `voice_train` row's loader pair)
# ---------------------------------------------------------------------------


def _train_loader(spec) -> None:
    """Preflight for the `voice_train` row. Real mode: fail the acquire with a
    readable error listing every missing RVC piece BEFORE a job starts; mock
    mode: only the mock script must exist."""
    if config.component_mode("rvc") == "real":
        missing = _rvc_training_missing()
        if missing:
            raise TrainingError(
                "RVC is not installed/complete for training -- missing: "
                + "; ".join(missing)
                + ". See docs/RVC_SETUP.md for the offline install steps."
            )
        log.info("voice_train loader: RVC training preflight OK (%s)", config.AUDIO_STUDIO_RVC_DIR)
        return
    if not Path(config.AUDIO_STUDIO_RVC_MOCK_SCRIPT).is_file():
        raise TrainingError(f"mock RVC trainer script missing: {config.AUDIO_STUDIO_RVC_MOCK_SCRIPT}")
    log.info("[mock rvc] voice_train loader: using %s", config.AUDIO_STUDIO_RVC_MOCK_SCRIPT)


def _train_unloader(spec) -> None:
    """Unloading `voice_train` (product switch is impossible under the
    exclusive lock, so in practice: Release VRAM, or the post-run cleanup)
    aborts any live trainer subprocess -- the panic button genuinely stops an
    overnight run and frees the GPU."""
    if cancel_training(reason="model manager unload / Release VRAM"):
        log.info("voice_train unloader: aborted the live training subprocess")


def register_train_with_manager(manager) -> None:
    """Attach the loader/unloader pair for the `voice_train` row (idempotent).
    Called by the service before every training acquire."""
    manager.register_inprocess(config.AUDIO_STUDIO_TRAIN_KEY, _train_loader, _train_unloader)


def _rvc_training_missing() -> List[str]:  # pragma: no cover - real check, Phase 8
    """The RVC files training needs present (real mode). Returns the list of
    missing pieces (empty == OK)."""
    sr_tag = config.AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG
    required = {
        "RVC python (AUDIO_STUDIO_RVC_PYTHON_EXE)": config.AUDIO_STUDIO_RVC_PYTHON_EXE,
        "RVC train.py": Path(config.AUDIO_STUDIO_RVC_DIR) / "infer" / "modules" / "train" / "train.py",
        "HuBERT (AUDIO_STUDIO_RVC_HUBERT_PATH)": config.AUDIO_STUDIO_RVC_HUBERT_PATH,
        "RMVPE (AUDIO_STUDIO_RVC_RMVPE_PATH)": config.AUDIO_STUDIO_RVC_RMVPE_PATH,
        f"pretrained f0G{sr_tag}.pth": Path(config.AUDIO_STUDIO_RVC_PRETRAINED_DIR) / f"f0G{sr_tag}.pth",
        f"pretrained f0D{sr_tag}.pth": Path(config.AUDIO_STUDIO_RVC_PRETRAINED_DIR) / f"f0D{sr_tag}.pth",
    }
    return [label for label, path in required.items() if not Path(path).exists()]


# ---------------------------------------------------------------------------
# The training worker
# ---------------------------------------------------------------------------


def _consume_output(run: TrainingRun, proc: subprocess.Popen, log_file, *, epochs: int) -> None:
    """Line-by-line stdout reader for one step: mirror to the run log, keep a
    tail for error surfacing, and fold parsed facts into the pollable job
    (phase labels, epoch/loss, the bounded loss curve). Progress fraction is
    driven by epoch/total during the train step; other steps show a phase."""
    job = run.job
    loss_history: List[List[float]] = list(job.to_public()["meta"].get("loss_history", []))
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if not line:
            continue
        log_file.write(line + "\n")
        run.log_tail.append(line)
        facts = parse_progress_line(line)
        if not facts:
            continue
        if "phase" in facts:
            job.update(phase=facts["phase"])
            continue
        if "epoch" in facts:
            epoch = facts["epoch"]
            meta: Dict[str, Any] = {"epoch": epoch, "epochs": epochs}
            if "loss" in facts:
                meta["loss"] = facts["loss"]
                append_loss(loss_history, epoch, facts["loss"])
                meta["loss_history"] = list(loss_history)
            job.update_meta(**meta)
            loss_bit = f" — loss {facts['loss']:.3f}" if "loss" in facts else ""
            job.update(
                progress=(epoch / epochs) if epochs else None,
                phase=f"Training — epoch {epoch}/{epochs}{loss_bit}",
            )
            continue
        # A within-phase progress marker (preprocess/feature counts).
        step, total = facts["step"], facts["total_steps"]
        if "loss" in facts:
            append_loss(loss_history, step, facts["loss"])
            job.update_meta(loss=facts["loss"], loss_history=list(loss_history))


def _tail_excerpt(run: TrainingRun, lines: int = 12) -> str:
    return "\n".join(list(run.log_tail)[-lines:])


def run_training(run: TrainingRun) -> None:
    """The worker body (executes on the job's background thread; the service
    acquired the exclusive `voice_train` row BEFORE starting it). Builds the
    dataset, runs each RVC pipeline step as a subprocess (streaming progress
    into the job), ensures the `.pth` + `.index` exist, publishes the voice
    model to the shared library, and ALWAYS releases the exclusive lock +
    deletes the dataset (the user's audio) on the way out."""
    job = run.job
    manager = model_manager.get_manager()
    dataset_dir = run.run_dir / "dataset"
    outputs_dir = run.run_dir / "outputs"
    mode = config.component_mode("rvc")
    epochs = int(run.preset["total_epochs"])
    try:
        job.mark_running(phase="Preparing the training dataset…")
        run.run_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        count = build_dataset(dataset_dir, run.clips)
        minutes = dataset_minutes(run.clips)
        steps = build_commands(run.run_dir, run.preset, run.model_id)
        # The exact invocations, kept for Phase-8 debugging / manual re-runs.
        (run.run_dir / "train_command.txt").write_text(
            "\n\n".join(f"# {s.label}\n" + " ".join(s.command) for s in steps) + "\n",
            encoding="utf-8",
        )
        job.update_meta(
            model_id=run.model_id, epochs=epochs, clip_count=count,
            dataset_minutes=round(minutes, 2),
            recommended_minutes=config.AUDIO_STUDIO_TRAIN_RECOMMENDED_MINUTES,
            trainer_mode=mode,
        )
        log.info(
            "voice training %s: %d clip(s) (~%.1f min), preset epochs=%s batch=%s sr=%s, "
            "mode=%s, %d step(s), run dir %s",
            job.id, count, minutes, epochs, run.preset["batch_size"],
            run.preset["sample_rate"], mode, len(steps), run.run_dir,
        )

        if run.cancel_requested.is_set():
            job.cancel()
            return

        with (run.run_dir / "train.log").open("w", encoding="utf-8") as log_file:
            for index, step in enumerate(steps):
                if run.cancel_requested.is_set():
                    job.cancel()
                    return
                job.update(phase=(
                    f"Launching RVC {step.label.replace('_', ' + ')}…" if mode == "real"
                    else f"Running the mock RVC trainer ({step.label})…"
                ))
                log_file.write(f"\n# ==== step {index + 1}/{len(steps)}: {step.label} ====\n")
                log_file.flush()
                proc = subprocess.Popen(
                    step.command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=str(run.run_dir),
                )
                run.proc = proc
                if run.cancel_requested.is_set():  # cancelled during launch
                    proc.terminate()
                _consume_output(run, proc, log_file, epochs=epochs)
                returncode = proc.wait()
                if run.cancel_requested.is_set():
                    job.cancel()
                    log.info("voice training %s: cancelled (step '%s' exit %s)",
                             job.id, step.label, returncode)
                    return
                if returncode != 0:
                    job.fail(
                        f"the RVC {step.label} step exited with code {returncode}. "
                        f"Last output:\n{_tail_excerpt(run)}\n"
                        f"(full log: {run.run_dir / 'train.log'})"
                    )
                    return

        # Collect the produced .pth.
        produced_pth = sorted(outputs_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
        if not produced_pth:
            job.fail(
                f"the trainer finished but produced no .pth in {outputs_dir} "
                f"— see {run.run_dir / 'train.log'}"
            )
            return
        pth_path = produced_pth[-1]

        # Ensure a .index exists: the mock's final step already wrote one; the
        # real pipeline builds it in-process from the extracted features here.
        job.update(phase="Building the retrieval index…")
        index_path: Optional[Path] = outputs_dir / f"{run.model_id}.index"
        if not index_path.is_file():
            if mode == "real" and _build_index_real(run.run_dir, index_path):
                pass
            else:
                index_path = None

        meta_snapshot = job.to_public()["meta"]
        final_loss = meta_snapshot.get("loss")
        stored = _publish_voice_model(
            pth_path,
            run.model_id,
            {
                "id": run.model_id,
                "label": run.name,
                "mode": run.mode,
                "source": "trained",
                "sample_rate": run.preset["sample_rate"],
                "has_index": index_path is not None,
                "clip_count": count,
                "dataset_minutes": round(minutes, 2),
                "epochs": epochs,
                "final_loss": final_loss,
                "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "trainer_mode": mode,
                "job_id": job.id,
            },
            index_src=index_path,
        )
        job.update_meta(
            voice_model_id=run.model_id,
            voice_model_filename=stored.name,
            has_index=index_path is not None,
            download_url=f"/api/audio_studio/voice_model/{run.model_id}/download",
            index_download_url=(
                f"/api/audio_studio/voice_model/{run.model_id}/index/download"
                if index_path is not None else None
            ),
            final_loss=final_loss,
        )
        job.complete(
            phase=(
                f"Training complete — voice model '{run.model_id}' is in the library"
                + (" (+ retrieval index)" if index_path is not None else "")
                + (f", final loss {final_loss:.3f}" if isinstance(final_loss, float) else "")
            ),
        )
        log.info("voice training %s: published %s (%d bytes%s)",
                 job.id, stored.name, stored.stat().st_size,
                 " + index" if index_path is not None else "")
    except TrainingError as exc:
        job.fail(str(exc))
    finally:
        # Privacy: the uploaded audio never outlives the run. The generated
        # config + trainer log stay for Phase-8 debugging.
        import shutil

        shutil.rmtree(dataset_dir, ignore_errors=True)
        run.clips = []
        # Release the exclusive GPU lock (no-op if Release VRAM already did).
        try:
            manager.unload_product(config.AUDIO_STUDIO_TRAIN_PRODUCT_ID)
        except Exception:  # noqa: BLE001 -- releasing must never mask the run's outcome
            log.exception("voice training %s: releasing the exclusive lock failed", job.id)
