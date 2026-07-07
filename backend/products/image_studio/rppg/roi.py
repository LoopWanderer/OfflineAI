"""roi.py -- face ROI tracing for rPPG (Task 4.2), the ENGINE touchpoint.

`01_PROJECT_DESIGN.md` §4.2 "rPPG" + the risk row "rPPG accuracy --
light/motion-sensitive; not medical; wellness/novelty only; say so". This module
turns an uploaded face clip into the raw material POS needs: a per-frame mean-RGB
trace of the forehead/cheek skin ROI, plus the per-frame motion/lighting quality
metrics `estimate.py` gates on so a shaky/dim clip yields an honest "unreliable"
instead of a bogus number.

**How it is served (`01_PROJECT_DESIGN.md` "How models are served").** The ROI
extractor is an ``inprocess`` model (MODEL_TABLE key ``rppg``, engine
``inprocess``, **0GB -- CPU only**): MediaPipe FaceMesh loads directly in Python,
NOT through llama-server or ComfyUI. So the loader/unloader pair below is
registered with the Model Manager via `register_inprocess()` exactly like
TripoSR (Task 4.1) and whisper (Task 0.10) -- but at 0GB, so acquiring ``rppg``
keeps the VRAM meter FLAT (the Task-4.2 "No GPU load ... zero VRAM use").

**Mock / real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2).** Behind the
`component_mode("rppg")` switch, and this is the *only* mocked touchpoint in the
whole rPPG mode:

  * ``RealFaceROI`` (written now, executed only in Phase 8): loads MediaPipe
    FaceMesh (CPU) and, per frame, projects the forehead + cheek landmarks to a
    polygon mask, averaging the skin pixels inside it. Import-lazy so the sandbox
    never needs mediapipe; a missing package raises a clear
    `RPPGModelMissingError`.
  * ``MockFaceROI`` (the sandbox default): NO mediapipe. Averages a fixed
    geometric forehead/cheek box (`config.RPPG_MOCK_ROI_BOX`) -- but it still
    reads the REAL decoded pixels, so the RGB trace and the motion/lighting
    metrics are genuine and POS runs for real on them. Only the *landmark
    precision* of the ROI is a Phase-8 upgrade.

Everything else here -- opencv video decode, the RGB averaging, the motion proxy
(mean inter-frame ROI change, a real, engine-agnostic number), the brightness /
clipping metrics -- runs FOR REAL in the sandbox. The POS algorithm downstream
(`estimate.py`) is pure numpy/scipy and also runs for real; nothing about rPPG
needs a GPU. All Python is OS-agnostic (`pathlib`, no shell-outs) so it behaves
identically on the Linux sandbox and the Windows production box.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from backend import config

log = logging.getLogger("offline_ai.image_studio.rppg")

# A progress callback: (fraction 0..1, phase label).
ProgressCb = Callable[[float, str], None]

# The ROI region is resized to this fixed square (grey) before the inter-frame
# motion diff, so consecutive frames are comparable even when the real-mode
# landmark ROI box moves/resizes between frames. Large enough to preserve skin
# texture (so a genuine head/camera shift registers as motion) while staying
# cheap.
_MOTION_PATCH_PX = 64


class ROIError(RuntimeError):
    """Base class for everything this module raises."""


class VideoDecodeError(ROIError):
    """The uploaded clip could not be decoded into frames (bad/empty/corrupt
    file, or no video decoder available). Surfaced to the user as a clean error,
    NOT an "unreliable reading" (there was no signal to assess at all)."""


class RPPGModelMissingError(ROIError):
    """MediaPipe is not installed/available. Only the REAL path raises this
    (Phase 8); the sandbox mock never needs it."""


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# The ROI signal (the output all extractors produce)
# ---------------------------------------------------------------------------


@dataclass
class ROISignal:
    """A traced clip: the per-frame mean-RGB skin signal POS consumes, plus the
    quality metrics `estimate.py` gates on. Arrays are all length N (analysed
    frames, in order); `rgb` is (N, 3) float in 0..255 with any not-found frames
    linearly interpolated so POS sees a continuous trace, while `found` records
    which frames actually had a located ROI (for the coverage gate)."""

    rgb: np.ndarray            # (N, 3) mean R,G,B of the ROI per frame
    fps: float
    found: np.ndarray          # (N,) bool -- was a face ROI located this frame
    motion: np.ndarray         # (N,) inter-frame ROI change proxy, 0..1
    brightness: np.ndarray     # (N,) ROI mean luma, 0..255
    clip_frac: np.ndarray      # (N,) fraction of ROI pixels crushed/blown-out
    backend: str               # "mock" | "real"
    width: int = 0
    height: int = 0
    fps_estimated: bool = False  # True if fps came from a fallback, not the file
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def found_count(self) -> int:
        return int(np.count_nonzero(self.found))

    @property
    def coverage(self) -> float:
        return self.found_count / self.frame_count if self.frame_count else 0.0

    def quality_summary(self) -> Dict[str, float]:
        """Aggregated quality metrics -- what `estimate.py` gates on and the UI
        shows. Motion/brightness/clipping are averaged over the found frames
        (the ones the signal is actually built from)."""
        found = self.found if self.found.any() else np.ones(self.frame_count, bool)
        return {
            "frame_count": float(self.frame_count),
            "fps": float(self.fps),
            "duration_s": float(self.duration_s),
            "coverage": float(self.coverage),
            "mean_motion": float(np.nanmean(self.motion[found])) if self.frame_count else 0.0,
            "mean_brightness": float(np.nanmean(self.brightness[found])) if self.frame_count else 0.0,
            "mean_clip_frac": float(np.nanmean(self.clip_frac[found])) if self.frame_count else 0.0,
        }


# ---------------------------------------------------------------------------
# Video decode (opencv; real in the sandbox)
# ---------------------------------------------------------------------------


@dataclass
class _VideoProbe:
    fps: float
    frame_count: int
    width: int
    height: int
    fps_estimated: bool


def _probe_video(path: Path):
    """Open `path` with opencv and return (cap, _VideoProbe). Raises
    `VideoDecodeError` if it cannot be opened / has no readable frames. fps falls
    back to 30 when the container does not report it (common for MediaRecorder
    webm) -- flagged so the caller can note the estimate."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - opencv is a base dependency
        raise VideoDecodeError(
            "no video decoder available (opencv-python-headless not installed)"
        ) from exc

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError(f"could not open clip '{path.name}' (unsupported/corrupt)")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps_estimated = False
    if not (fps > 0):
        fps = 30.0
        fps_estimated = True
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    return cap, _VideoProbe(fps, frame_count, width, height, fps_estimated)


def _downscale(frame: np.ndarray, max_long_edge: int) -> np.ndarray:
    """Downscale a BGR frame so its long edge is at most `max_long_edge` (rPPG
    needs a colour trace, not detail). Returns the frame unchanged when already
    small enough."""
    import cv2

    h, w = frame.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_long_edge or long_edge == 0:
        return frame
    scale = max_long_edge / float(long_edge)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# The extractor contract (mock + real share it)
# ---------------------------------------------------------------------------


class FaceROIExtractor(ABC):
    """The frozen interface the Model Manager drives and `service.py` calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks (MediaPipe
    FaceMesh in real mode; a no-op in mock). `extract` is the one operation --
    a template method here that owns video decode, the per-frame RGB averaging,
    and the motion/lighting metrics, delegating only the actual ROI *selection*
    to the subclass's `_select_roi` (a fixed box for mock, landmarks for real).
    Thread-safety mirrors TripoSR: one extraction runs at a time under the Model
    Manager's product lock, but load()/unload() may fire from Release VRAM on
    another thread, so the loaded flag is guarded."""

    backend = "base"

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
    def _select_roi(self, frame_rgb: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """Given one RGB frame (H, W, 3 uint8), return `(mask, box)` where `mask`
        is a bool (H, W) array selecting the skin ROI pixels (or None if no face
        was found this frame) and `box` is the ROI's `(x0, y0, x1, y1)` bounding
        box used for the motion proxy (or None -> the whole frame is used)."""

    # -- the template extract() ----------------------------------------------

    def extract(
        self,
        video_path: Path,
        *,
        on_progress: Optional[ProgressCb] = None,
    ) -> ROISignal:
        """Decode `video_path` and trace its forehead/cheek ROI, returning an
        `ROISignal`. Emits progress via `on_progress(fraction, phase)`. Raises
        `VideoDecodeError` if the clip cannot be decoded at all."""
        import cv2

        progress = on_progress or _noop_progress
        self.load()

        cap, probe = _probe_video(video_path)
        max_edge = config.RPPG_MAX_FRAME_LONG_EDGE
        max_frames = int(config.RPPG_MAX_ANALYSIS_SECONDS * probe.fps)

        rgb: List[Tuple[float, float, float]] = []
        found: List[bool] = []
        motion: List[float] = []
        brightness: List[float] = []
        clip_frac: List[float] = []
        prev_patch: Optional[np.ndarray] = None
        out_w = out_h = 0

        progress(0.05, "Decoding clip…")
        try:
            idx = 0
            while idx < max_frames:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_bgr = _downscale(frame_bgr, max_edge)
                out_h, out_w = frame_bgr.shape[:2]
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                mask, box = self._select_roi(frame_rgb)
                if mask is not None and mask.any():
                    pixels = frame_rgb[mask]  # (K, 3)
                    mean_rgb = pixels.mean(axis=0)
                    luma = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
                    bright = float(luma.mean())
                    clip = float(np.mean((luma < 8) | (luma > 247)))
                    is_found = True
                else:
                    mean_rgb = np.array([np.nan, np.nan, np.nan])
                    bright = np.nan
                    clip = np.nan
                    is_found = False

                # Motion proxy: mean abs diff of the ROI-box patch (resized to a
                # fixed 32x32 grey) vs the previous frame's. Engine-agnostic, and
                # the primary discriminator for a "deliberately moving" clip.
                patch = _motion_patch(frame_rgb, box)
                if prev_patch is not None:
                    motion.append(float(np.mean(np.abs(patch - prev_patch)) / 255.0))
                else:
                    motion.append(0.0)
                prev_patch = patch

                rgb.append(tuple(mean_rgb))
                found.append(is_found)
                brightness.append(bright)
                clip_frac.append(clip)
                idx += 1
                if idx % 30 == 0:
                    frac = 0.05 + 0.80 * min(1.0, idx / float(max(1, max_frames)))
                    progress(min(0.85, frac), f"Tracing face ROI… ({idx} frames)")
        finally:
            cap.release()

        if not rgb:
            raise VideoDecodeError(
                f"clip '{video_path.name}' decoded to zero frames -- nothing to analyse"
            )

        progress(0.9, "Assembling signal…")
        rgb_arr = _interpolate_nan_rows(np.asarray(rgb, dtype=np.float64))
        signal = ROISignal(
            rgb=rgb_arr,
            fps=probe.fps,
            found=np.asarray(found, dtype=bool),
            motion=np.asarray(motion, dtype=np.float64),
            brightness=_interpolate_nan(np.asarray(brightness, dtype=np.float64)),
            clip_frac=_interpolate_nan(np.asarray(clip_frac, dtype=np.float64)),
            backend=self.backend,
            width=out_w,
            height=out_h,
            fps_estimated=probe.fps_estimated,
            meta={"source": video_path.name, "roi": self.__class__.__name__},
        )
        log.info("[rppg %s] traced %d frames @ %.1ffps (coverage %.0f%%, backend %s) "
                 "from '%s'", self.backend, signal.frame_count, signal.fps,
                 signal.coverage * 100.0, self.backend, video_path.name)
        progress(0.95, "Signal ready")
        return signal


def _motion_patch(frame_rgb: np.ndarray, box: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """A fixed-size (32x32) grey patch of the ROI region, so consecutive frames
    are diffable even when the ROI box moves/resizes between frames."""
    import cv2

    h, w = frame_rgb.shape[:2]
    if box is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = box
        x0 = max(0, min(w - 1, x0)); x1 = max(x0 + 1, min(w, x1))
        y0 = max(0, min(h - 1, y0)); y1 = max(y0 + 1, min(h, y1))
    crop = frame_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        crop = frame_rgb
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return cv2.resize(
        grey, (_MOTION_PATCH_PX, _MOTION_PATCH_PX), interpolation=cv2.INTER_AREA
    ).astype(np.float64)


def _interpolate_nan(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs in a 1-D array (not-found frames); if every
    value is NaN, return zeros."""
    out = values.copy()
    nans = np.isnan(out)
    if not nans.any():
        return out
    if nans.all():
        return np.zeros_like(out)
    idx = np.arange(len(out))
    out[nans] = np.interp(idx[nans], idx[~nans], out[~nans])
    return out


def _interpolate_nan_rows(rows: np.ndarray) -> np.ndarray:
    """Column-wise NaN interpolation for an (N, 3) RGB trace."""
    out = rows.copy()
    for c in range(out.shape[1]):
        out[:, c] = _interpolate_nan(out[:, c])
    return out


# ---------------------------------------------------------------------------
# Mock extractor (sandbox / component_mode("rppg") == "mock")
# ---------------------------------------------------------------------------


class MockFaceROI(FaceROIExtractor):
    """Sandbox stand-in: NO mediapipe. Selects a fixed geometric forehead/cheek
    box (`config.RPPG_MOCK_ROI_BOX`) -- but reads the REAL decoded pixels, so the
    RGB trace and every quality metric are genuine and POS runs for real on them.
    Only the landmark precision of the ROI is a Phase-8 upgrade."""

    backend = "mock"

    def _do_load(self) -> None:
        log.info("[mock rppg] 'loaded' face ROI extractor (no MediaPipe in mock "
                 "mode; CPU-only, 0GB on the meter)")

    def _do_unload(self) -> None:
        log.info("[mock rppg] 'unloaded' face ROI extractor")

    def _select_roi(self, frame_rgb: np.ndarray):
        h, w = frame_rgb.shape[:2]
        fx0, fy0, fx1, fy1 = config.RPPG_MOCK_ROI_BOX
        x0, y0 = int(fx0 * w), int(fy0 * h)
        x1, y1 = int(fx1 * w), int(fy1 * h)
        x1 = max(x0 + 1, x1); y1 = max(y0 + 1, y1)
        mask = np.zeros((h, w), dtype=bool)
        mask[y0:y1, x0:x1] = True
        return mask, (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Real extractor (written now, executed in Phase 8)
# ---------------------------------------------------------------------------


class RealFaceROI(FaceROIExtractor):
    """The real MediaPipe FaceMesh path. Import-lazy so the sandbox never needs
    mediapipe; blind-authored from the FaceMesh API and reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md). A missing package raises a clear
    `RPPGModelMissingError`. FaceMesh runs on the CPU -- zero VRAM."""

    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._mesh = None

    def _do_load(self) -> None:  # pragma: no cover - real path, Phase 8
        try:
            import mediapipe as mp
        except Exception as exc:  # noqa: BLE001
            raise RPPGModelMissingError(
                "MediaPipe is not installed. `pip install mediapipe` (CPU) before "
                "flipping COMPONENT_MODE['rppg'] to 'real'. Underlying error: "
                f"{exc}"
            ) from exc
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=config.RPPG_FACE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.RPPG_FACE_MIN_DETECTION_CONFIDENCE,
        )
        log.info("MediaPipe FaceMesh loaded (CPU, single face)")

    def _do_unload(self) -> None:  # pragma: no cover - real path, Phase 8
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:  # noqa: BLE001
                log.debug("FaceMesh close failed (ignored)", exc_info=True)
        self._mesh = None
        log.info("MediaPipe FaceMesh unloaded")

    def _select_roi(self, frame_rgb: np.ndarray):  # pragma: no cover - real path, Phase 8
        import cv2

        h, w = frame_rgb.shape[:2]
        result = self._mesh.process(frame_rgb)
        if not result.multi_face_landmarks:
            return None, None
        landmarks = result.multi_face_landmarks[0].landmark

        def _poly(indices):
            pts = np.array(
                [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices],
                dtype=np.int32,
            )
            return pts

        mask = np.zeros((h, w), dtype=np.uint8)
        for indices in (
            config.RPPG_FOREHEAD_LANDMARKS,
            config.RPPG_LEFT_CHEEK_LANDMARKS,
            config.RPPG_RIGHT_CHEEK_LANDMARKS,
        ):
            pts = _poly(indices)
            if len(pts) >= 3:
                cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
        bool_mask = mask.astype(bool)
        if not bool_mask.any():
            return None, None
        ys, xs = np.nonzero(bool_mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        return bool_mask, box


# ---------------------------------------------------------------------------
# Singleton + Model-Manager registration (mirrors triposr.py)
# ---------------------------------------------------------------------------

_extractor: Optional[FaceROIExtractor] = None
_guard = threading.Lock()


def build_extractor() -> FaceROIExtractor:
    """Construct the mock or real extractor per `component_mode('rppg')`.
    (Public so a Phase-8 check / a test can build one directly.)"""
    if config.component_mode("rppg") == "real":
        return RealFaceROI()
    return MockFaceROI()


def get_extractor() -> FaceROIExtractor:
    """The app-wide face ROI extractor (created lazily, thread-safe)."""
    global _extractor
    with _guard:
        if _extractor is None:
            _extractor = build_extractor()
        return _extractor


def reset_extractor() -> None:
    """Drop the singleton (tests use this to flip modes cleanly)."""
    global _extractor
    with _guard:
        if _extractor is not None:
            try:
                _extractor.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_extractor: unload failed (ignored)", exc_info=True)
        _extractor = None


def register_with_manager(manager) -> None:
    """Register the rPPG (`rppg`) in-process loader/unloader pair so the Model
    Manager owns its lifecycle (mirrors `triposr.register_with_manager`). The
    MODEL_TABLE entry is 0GB, so acquiring it never moves the VRAM meter.
    Idempotent."""
    manager.register_inprocess(
        config.RPPG_KEY,
        loader=lambda spec: get_extractor().load(),
        unloader=lambda spec: get_extractor().unload(),
    )
