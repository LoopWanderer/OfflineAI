"""delivery_feedback.py -- objective delivery signals per recorded line (Task 6.7).

`01_PROJECT_DESIGN.md` §7.2 item 4: "per recorded line: speech-emotion
classification via `Dpngtm/wav2vec2-emotion-recognition`, facial-expression
classification via `mo-thecreator/vit-Facial-Expression-Recognition` on webcam
frames (if the user enables camera), and pacing metrics (words/min, pauses) from
whisper timestamps -- compared against an 'intended delivery' the user selects
per line (e.g. angry/sad/calm, fast/slow), reported as objective signals
('detected: mostly neutral; intended: angry') with the honest note: 'These are
objective signals from small models -- not a judgment of good acting.'"

This module owns three things:

  1. **Two small in-process classifiers**, behind the frozen mock/real split
     (`dev_phases/01_SANDBOX_WORKFLOW.md` §2), sharing ONE Model-Manager row
     (`config.ACTING_CLASSIFIER_KEY == "acting_emotion"`, engine ``inprocess``,
     ~1GB) so they load together and swap cleanly with XTTS/whisper:
       * ``SpeechEmotionClassifier`` -- wav2vec2 SER over the recorded audio.
       * ``FacialExpressionClassifier`` -- ViT FER over a webcam still.
     The REAL implementations (`RealSpeechEmotion`/`RealFacialExpression`) are
     written now but executed only in Phase 8 (import-lazy torch/transformers;
     a missing package raises a clear error). The MOCK implementations (the
     sandbox default) produce a DETERMINISTIC probability distribution over the
     real label set from a hash of the input bytes -- real plumbing, not a
     ``return None`` stub -- so the whole detect -> compare-to-intent -> report
     pipeline runs end to end in the sandbox. Only the emotion/expression
     ACCURACY is a hardware ledger row (docs/DEFERRED_VERIFICATION.md).

  2. **Pacing metrics** (`compute_pacing`) -- pure Python over the whisper
     transcript's word count + duration + timestamped segments: words/min, a
     slow/medium/fast bucket, and the number/length of deliberate pauses
     (inter-segment gaps >= `config.ACTING_PAUSE_MIN_S`). Runs FOR REAL in the
     sandbox regardless of engine mode.

  3. **The report** (`build_report`) -- assembles the objective signals: each
     detected top label vs the intended delivery, reported as honest strings
     ("detected: mostly neutral; intended: angry"), with the verbatim note
     (`config.ACTING_HONEST_NOTE`) stamped on every result.

All Python is OS-agnostic (`pathlib`, no shell-outs in the shared paths).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend import config, model_manager

log = logging.getLogger("offline_ai.atelier.acting_coach.delivery")

SER_KEY = config.ACTING_CLASSIFIER_KEY   # the shared MODEL_TABLE row (SER + FER)
FER_KEY = config.ACTING_CLASSIFIER_KEY

# The component_mode selectors (fall back to EXECUTION_MODE, like `dance_pose`).
# Both classifiers flip together in Phase 8; named separately so a future phase
# can bring one online before the other if needed.
_SER_MODE = "acting_ser"
_FER_MODE = "acting_fer"


class DeliveryError(RuntimeError):
    """Base class for everything this module raises."""


class ClassifierModelMissingError(DeliveryError):
    """A REAL classifier's package/weights are not installed/available. Only the
    REAL path raises this (Phase 8); the sandbox mock never needs them."""


# ---------------------------------------------------------------------------
# Result of one classification
# ---------------------------------------------------------------------------


@dataclass
class EmotionResult:
    """One classifier's output: the top label + the full probability
    distribution (sorted, highest first) + which backend produced it."""

    top: str
    scores: Dict[str, float]        # label -> probability, sums to ~1.0
    backend: str                    # "mock" | "real"
    model: str

    @property
    def confidence(self) -> float:
        return float(self.scores.get(self.top, 0.0))

    def ranked(self) -> List[Tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)

    def to_public(self) -> Dict[str, Any]:
        return {
            "top": self.top,
            "confidence": round(self.confidence, 3),
            "scores": {k: round(v, 3) for k, v in self.ranked()},
            "backend": self.backend,
            "model": self.model,
        }


# ---------------------------------------------------------------------------
# The deterministic mock distribution (shared by both mock classifiers)
# ---------------------------------------------------------------------------


def _deterministic_distribution(
    data: bytes, labels: Sequence[str], *, hint: Optional[str] = None
) -> Dict[str, float]:
    """A DETERMINISTIC probability distribution over `labels` derived from a hash
    of `data` -- so the same recording always yields the same signal, and a
    different recording can yield a different one (the property a real classifier
    has), without any real audio/image analysis. When `hint` names a label it is
    boosted so it becomes the top class: this is the sandbox demo aid (honored
    only in mock mode) that lets a reviewer see the compare-to-intent path light
    up deterministically -- the REAL classifiers ignore it entirely."""
    digest = hashlib.sha256(data or b"").digest()
    weights: List[float] = []
    for i, _label in enumerate(labels):
        byte = digest[i % len(digest)]
        weights.append(0.05 + (byte / 255.0) * 0.95)
    if hint and hint in labels:
        weights[list(labels).index(hint)] += 2.5
    total = sum(weights) or 1.0
    return {label: w / total for label, w in zip(labels, weights)}


# ===========================================================================
# Speech-emotion classifier (SER) -- Dpngtm/wav2vec2-emotion-recognition
# ===========================================================================


class SpeechEmotionClassifier(ABC):
    """Frozen contract shared by the mock + real SER. `classify()` takes the raw
    recording bytes (or a path) and returns an `EmotionResult` over
    `config.ACTING_SER_LABELS`."""

    backend: str = "mock"
    name: str = "speech-emotion"

    def load(self) -> None:  # pragma: no cover - trivial base
        pass

    def unload(self) -> None:  # pragma: no cover - trivial base
        pass

    @abstractmethod
    def classify(self, audio: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:
        ...


class MockSpeechEmotion(SpeechEmotionClassifier):
    """Sandbox behavior mock (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): NO torch,
    NO weights. Hashes the recording bytes into a real probability distribution
    over the 8 SER classes so the whole detect -> compare -> report pipeline runs
    for real; a `hint` (the demo aid) biases the top class. Real accuracy is a
    Phase-8 ledger row."""

    backend = "mock"
    name = "mock-wav2vec2-ser"

    def classify(self, audio: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:
        data = _read_bytes(audio)
        scores = _deterministic_distribution(data, config.ACTING_SER_LABELS, hint=hint)
        top = max(scores, key=scores.get)
        return EmotionResult(top=top, scores=scores, backend=self.backend, model=self.name)


class RealSpeechEmotion(SpeechEmotionClassifier):
    """REAL wav2vec2 SER (`Dpngtm/wav2vec2-emotion-recognition`). Import-lazy so
    the sandbox never needs torch/transformers; blind-authored from the model's
    documented interface and reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md). Loads the model once, keeps it resident
    until `unload()`."""

    backend = "real"
    name = "wav2vec2-emotion-recognition"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._extractor = None
        self._id2label: Optional[Dict[int, str]] = None

    def load(self) -> None:  # pragma: no cover - Phase 8 (needs torch + weights)
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch  # noqa: F401
                from transformers import (
                    AutoFeatureExtractor,
                    AutoModelForAudioClassification,
                )
            except ImportError as exc:
                raise ClassifierModelMissingError(
                    "the real speech-emotion classifier needs torch + transformers "
                    "(install requirements.txt on the production machine)"
                ) from exc
            model_id = config.MODEL_TABLE[config.ACTING_CLASSIFIER_KEY].model_id.split("+")[0].strip()
            self._extractor = AutoFeatureExtractor.from_pretrained(model_id)
            self._model = AutoModelForAudioClassification.from_pretrained(model_id)
            self._model.eval()
            self._id2label = dict(self._model.config.id2label)
            log.info("[real ser] loaded %s", model_id)

    def unload(self) -> None:  # pragma: no cover - Phase 8
        with self._lock:
            self._model = None
            self._extractor = None
            self._id2label = None

    def classify(self, audio: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:  # pragma: no cover - Phase 8
        self.load()
        import torch

        waveform, sr = _decode_audio_16k(audio)
        inputs = self._extractor(waveform, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        scores = _map_scores(probs, self._id2label, config.ACTING_SER_LABELS)
        top = max(scores, key=scores.get)
        return EmotionResult(top=top, scores=scores, backend=self.backend, model=self.name)


# ===========================================================================
# Facial-expression classifier (FER) -- mo-thecreator/vit-Facial-Expression
# ===========================================================================


class FacialExpressionClassifier(ABC):
    """Frozen contract shared by the mock + real FER. `classify()` takes a webcam
    still (image bytes) and returns an `EmotionResult` over
    `config.ACTING_FER_LABELS`."""

    backend: str = "mock"
    name: str = "facial-expression"

    def load(self) -> None:  # pragma: no cover - trivial base
        pass

    def unload(self) -> None:  # pragma: no cover - trivial base
        pass

    @abstractmethod
    def classify(self, image: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:
        ...


class MockFacialExpression(FacialExpressionClassifier):
    """Sandbox behavior mock: NO torch/weights. Hashes the frame bytes into a
    real distribution over the 7 FER classes; a `hint` biases the top class."""

    backend = "mock"
    name = "mock-vit-fer"

    def classify(self, image: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:
        data = _read_bytes(image)
        scores = _deterministic_distribution(data, config.ACTING_FER_LABELS, hint=hint)
        top = max(scores, key=scores.get)
        return EmotionResult(top=top, scores=scores, backend=self.backend, model=self.name)


class RealFacialExpression(FacialExpressionClassifier):
    """REAL ViT FER (`mo-thecreator/vit-Facial-Expression-Recognition`).
    Import-lazy; blind-authored and reconciled in Phase 8. A real webcam frame
    may need a face crop first (a Phase-8 ledger note)."""

    backend = "real"
    name = "vit-Facial-Expression-Recognition"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._id2label: Optional[Dict[int, str]] = None

    def load(self) -> None:  # pragma: no cover - Phase 8 (needs torch + weights)
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch  # noqa: F401
                from transformers import AutoImageProcessor, AutoModelForImageClassification
            except ImportError as exc:
                raise ClassifierModelMissingError(
                    "the real facial-expression classifier needs torch + transformers "
                    "(install requirements.txt on the production machine)"
                ) from exc
            model_id = "mo-thecreator/vit-Facial-Expression-Recognition"
            self._processor = AutoImageProcessor.from_pretrained(model_id)
            self._model = AutoModelForImageClassification.from_pretrained(model_id)
            self._model.eval()
            self._id2label = dict(self._model.config.id2label)
            log.info("[real fer] loaded %s", model_id)

    def unload(self) -> None:  # pragma: no cover - Phase 8
        with self._lock:
            self._model = None
            self._processor = None
            self._id2label = None

    def classify(self, image: Union[bytes, Path], *, hint: Optional[str] = None) -> EmotionResult:  # pragma: no cover - Phase 8
        self.load()
        import io

        import torch
        from PIL import Image

        data = _read_bytes(image)
        pil = Image.open(io.BytesIO(data)).convert("RGB")
        inputs = self._processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        scores = _map_scores(probs, self._id2label, config.ACTING_FER_LABELS)
        top = max(scores, key=scores.get)
        return EmotionResult(top=top, scores=scores, backend=self.backend, model=self.name)


# ---------------------------------------------------------------------------
# Small shared helpers for the real path
# ---------------------------------------------------------------------------


def _read_bytes(source: Union[bytes, Path, str]) -> bytes:
    if isinstance(source, bytes):
        return source
    return Path(source).read_bytes()


def _map_scores(
    probs: Sequence[float], id2label: Optional[Dict[int, str]], canonical: Sequence[str]
) -> Dict[str, float]:  # pragma: no cover - Phase 8 helper
    """Map the model's raw per-index probabilities onto the module's canonical
    label set (lowercased match; unmatched model labels are dropped, missing
    canonical labels get 0.0), then renormalize."""
    raw: Dict[str, float] = {}
    for idx, prob in enumerate(probs):
        label = (id2label or {}).get(idx, str(idx))
        raw[str(label).strip().lower()] = float(prob)
    scores = {label: raw.get(label, 0.0) for label in canonical}
    total = sum(scores.values()) or 1.0
    return {label: value / total for label, value in scores.items()}


def _decode_audio_16k(audio: Union[bytes, Path]):  # pragma: no cover - Phase 8 helper
    """Decode `audio` to a mono 16kHz float waveform for wav2vec2. Uses soundfile
    when available; a clear error otherwise."""
    import io

    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise ClassifierModelMissingError(
            "decoding audio for the real SER needs soundfile + numpy"
        ) from exc
    data = _read_bytes(audio)
    waveform, sr = sf.read(io.BytesIO(data), dtype="float32")
    if getattr(waveform, "ndim", 1) > 1:
        waveform = waveform.mean(axis=1)
    if sr != 16000:
        # Simple linear resample -- reconciled/improved in Phase 8 if needed.
        target_len = int(round(len(waveform) * 16000 / sr))
        waveform = np.interp(
            np.linspace(0, len(waveform), target_len, endpoint=False),
            np.arange(len(waveform)), waveform,
        ).astype("float32")
        sr = 16000
    return waveform, sr


# ===========================================================================
# Classifier registry + Model-Manager integration
# ===========================================================================

_ser: Optional[SpeechEmotionClassifier] = None
_fer: Optional[FacialExpressionClassifier] = None
_guard = threading.Lock()


def build_ser() -> SpeechEmotionClassifier:
    if config.component_mode(_SER_MODE) == "real":
        return RealSpeechEmotion()
    return MockSpeechEmotion()


def build_fer() -> FacialExpressionClassifier:
    if config.component_mode(_FER_MODE) == "real":
        return RealFacialExpression()
    return MockFacialExpression()


def get_ser() -> SpeechEmotionClassifier:
    global _ser
    with _guard:
        if _ser is None:
            _ser = build_ser()
        return _ser


def get_fer() -> FacialExpressionClassifier:
    global _fer
    with _guard:
        if _fer is None:
            _fer = build_fer()
        return _fer


def reset_classifiers() -> None:
    """Drop the cached classifiers (tests use this to flip modes cleanly)."""
    global _ser, _fer
    with _guard:
        for clf in (_ser, _fer):
            if clf is not None:
                try:
                    clf.unload()
                except Exception:  # noqa: BLE001
                    log.debug("reset_classifiers: unload failed (ignored)", exc_info=True)
        _ser = None
        _fer = None


def _load_both(_spec) -> None:
    get_ser().load()
    get_fer().load()


def _unload_both(_spec) -> None:
    get_ser().unload()
    get_fer().unload()


def register_with_manager(manager) -> None:
    """Register the SHARED classifier row (`acting_emotion`) with the Model
    Manager so acquiring it loads BOTH small classifiers (mirrors
    `pose.register_with_manager`). Idempotent."""
    manager.register_inprocess(
        config.ACTING_CLASSIFIER_KEY,
        loader=_load_both,
        unloader=_unload_both,
    )


def acquire(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Make the classifiers resident under Acting Coach's product-scope through
    the Model Manager, swapping out any within-module sibling (VLM/XTTS/whisper)
    first so only one Acting engine is resident (one engine at a time, §7.1).
    ~1GB, but the acquire keeps the lazy-load + meter honest."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or config.ACTING_PRODUCT_ID
    register_with_manager(manager)
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings = loaded & (set(config.ACTING_ENGINE_KEYS) - {config.ACTING_CLASSIFIER_KEY})
    if status["active_product"] == product_id and siblings:
        log.info(
            "Acting Coach: swapping to the delivery classifiers -- unloading %s "
            "first (one engine at a time, §7.1)", sorted(siblings),
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [config.ACTING_CLASSIFIER_KEY])


# ===========================================================================
# Pacing metrics (pure -- runs for real in the sandbox)
# ===========================================================================


@dataclass
class PacingMetrics:
    """Words/min + pauses derived from the whisper transcript's word count,
    duration, and timestamped segments."""

    words: int
    duration_s: float
    wpm: float
    pace_label: str          # "slow" | "medium" | "fast"
    pauses: int
    pause_total_s: float
    longest_pause_s: float

    def to_public(self) -> Dict[str, Any]:
        return {
            "words": self.words,
            "duration_s": round(self.duration_s, 2),
            "wpm": round(self.wpm, 1),
            "pace_label": self.pace_label,
            "pauses": self.pauses,
            "pause_total_s": round(self.pause_total_s, 2),
            "longest_pause_s": round(self.longest_pause_s, 2),
        }


def pace_label_for_wpm(wpm: float) -> str:
    if wpm <= 0:
        return "medium"
    if wpm < config.ACTING_PACE_SLOW_WPM:
        return "slow"
    if wpm > config.ACTING_PACE_FAST_WPM:
        return "fast"
    return "medium"


def count_words(text: str) -> int:
    return len([tok for tok in (text or "").split() if any(ch.isalnum() for ch in tok)])


def compute_pacing(
    words: int,
    duration_s: float,
    segments: Optional[Sequence[Tuple[float, float]]] = None,
) -> PacingMetrics:
    """Pacing from the transcript's word count, the recording duration, and the
    whisper segment `(start, end)` timestamps. Pauses are inter-segment gaps at
    least `config.ACTING_PAUSE_MIN_S` long. Pure + deterministic -- the tests
    drive it with hand-built segments."""
    duration = max(0.01, float(duration_s))
    words = max(0, int(words))
    wpm = words / (duration / 60.0) if duration > 0 else 0.0

    pauses = 0
    pause_total = 0.0
    longest = 0.0
    ordered = sorted(
        [(float(s), float(e)) for s, e in (segments or []) if e >= s],
        key=lambda se: se[0],
    )
    for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:]):
        gap = next_start - prev_end
        if gap >= config.ACTING_PAUSE_MIN_S:
            pauses += 1
            pause_total += gap
            longest = max(longest, gap)

    return PacingMetrics(
        words=words,
        duration_s=duration,
        wpm=wpm,
        pace_label=pace_label_for_wpm(wpm),
        pauses=pauses,
        pause_total_s=pause_total,
        longest_pause_s=longest,
    )


# ===========================================================================
# The delivery report (objective signals vs intended delivery)
# ===========================================================================


@dataclass
class DeliveryReport:
    """The full per-line result: the objective signals, each compared to the
    intended delivery, plus the verbatim honest note."""

    line_index: int
    transcript: str
    intended_emotion: Optional[str]
    intended_pace: Optional[str]
    speech_emotion: EmotionResult
    facial_expression: Optional[EmotionResult]
    camera_enabled: bool
    pacing: PacingMetrics
    signals: List[str]
    emotion_match: Optional[bool]
    expression_match: Optional[bool]
    pace_match: Optional[bool]
    note: str = config.ACTING_HONEST_NOTE

    def to_public(self) -> Dict[str, Any]:
        return {
            "line_index": self.line_index,
            "transcript": self.transcript,
            "intended": {"emotion": self.intended_emotion, "pace": self.intended_pace},
            "speech_emotion": self.speech_emotion.to_public(),
            "facial_expression": (
                self.facial_expression.to_public() if self.facial_expression else None
            ),
            "camera_enabled": self.camera_enabled,
            "pacing": self.pacing.to_public(),
            "signals": list(self.signals),
            "matches": {
                "emotion": self.emotion_match,
                "expression": self.expression_match,
                "pace": self.pace_match,
            },
            "note": self.note,
        }


def _pct(value: float) -> str:
    return f"{round(value * 100)}%"


def _emotion_label(intent_id: Optional[str]) -> str:
    if not intent_id:
        return ""
    entry = config.ACTING_INTENT_EMOTIONS.get(intent_id)
    return entry["label"] if entry else intent_id


def build_report(
    *,
    line_index: int,
    transcript: str,
    intended_emotion: Optional[str],
    intended_pace: Optional[str],
    speech_emotion: EmotionResult,
    facial_expression: Optional[EmotionResult],
    pacing: PacingMetrics,
    camera_enabled: bool,
) -> DeliveryReport:
    """Assemble the objective-signals report from already-computed classifier
    results + pacing. Pure -- this is what the tests drive with known detected
    vs intended values, and what the service returns after classifying."""
    signals: List[str] = []
    intent_emotion = config.ACTING_INTENT_EMOTIONS.get(intended_emotion or "")

    # -- Speech emotion --
    ser_top = speech_emotion.top
    if intent_emotion is not None:
        want = intent_emotion["ser"]
        emotion_match = ser_top == want
        signals.append(
            f"Speech emotion -- detected: mostly {ser_top} ({_pct(speech_emotion.confidence)}); "
            f"intended: {_emotion_label(intended_emotion)} "
            f"-> {'match' if emotion_match else 'differs'}"
        )
    else:
        emotion_match = None
        signals.append(
            f"Speech emotion -- detected: mostly {ser_top} ({_pct(speech_emotion.confidence)}); "
            f"no intended emotion set"
        )

    # -- Facial expression (only when the camera was enabled) --
    if camera_enabled and facial_expression is not None:
        fer_top = facial_expression.top
        if intent_emotion is not None:
            want_fer = intent_emotion["fer"]
            expression_match = fer_top == want_fer
            signals.append(
                f"Facial expression -- detected: mostly {fer_top} "
                f"({_pct(facial_expression.confidence)}); intended: "
                f"{_emotion_label(intended_emotion)} "
                f"-> {'match' if expression_match else 'differs'}"
            )
        else:
            expression_match = None
            signals.append(
                f"Facial expression -- detected: mostly {fer_top} "
                f"({_pct(facial_expression.confidence)}); no intended emotion set"
            )
    else:
        expression_match = None
        signals.append(config.ACTING_CAMERA_OFF_NOTE)

    # -- Pacing --
    if intended_pace:
        pace_match = pacing.pace_label == intended_pace
        pace_tail = (
            f"intended: {config.ACTING_INTENT_PACES.get(intended_pace, {}).get('label', intended_pace)} "
            f"-> {'match' if pace_match else 'differs'}"
        )
    else:
        pace_match = None
        pace_tail = "no intended pace set"
    signals.append(
        f"Pacing -- {round(pacing.wpm)} words/min ({pacing.pace_label}), "
        f"{pacing.pauses} pause(s) totalling {round(pacing.pause_total_s, 1)}s; {pace_tail}"
    )

    return DeliveryReport(
        line_index=line_index,
        transcript=transcript,
        intended_emotion=intended_emotion,
        intended_pace=intended_pace,
        speech_emotion=speech_emotion,
        facial_expression=facial_expression if (camera_enabled and facial_expression) else None,
        camera_enabled=camera_enabled,
        pacing=pacing,
        signals=signals,
        emotion_match=emotion_match,
        expression_match=expression_match,
        pace_match=pace_match,
    )


# ===========================================================================
# High-level analysis entry point (used by the service)
# ===========================================================================


def analyze_line(
    *,
    line_index: int,
    transcript: str,
    duration_s: float,
    segments: Optional[Sequence[Tuple[float, float]]],
    audio: Union[bytes, Path],
    frame: Optional[Union[bytes, Path]],
    intended_emotion: Optional[str],
    intended_pace: Optional[str],
    camera_enabled: bool,
    ser_hint: Optional[str] = None,
    fer_hint: Optional[str] = None,
) -> DeliveryReport:
    """Classify the recording (SER) + optional webcam still (FER), compute pacing
    from the transcript timestamps, and assemble the report. The classifiers must
    already be acquired through the Model Manager by the caller (the service does
    this in its worker so lazy-load + the engine swap are honest). `ser_hint`/
    `fer_hint` are the mock-only demo aids (ignored by the real classifiers)."""
    ser_result = get_ser().classify(audio, hint=ser_hint)
    fer_result: Optional[EmotionResult] = None
    if camera_enabled and frame is not None:
        fer_result = get_fer().classify(frame, hint=fer_hint)

    pacing = compute_pacing(count_words(transcript), duration_s, segments)

    return build_report(
        line_index=line_index,
        transcript=transcript,
        intended_emotion=intended_emotion,
        intended_pace=intended_pace,
        speech_emotion=ser_result,
        facial_expression=fer_result,
        pacing=pacing,
        camera_enabled=camera_enabled,
    )
