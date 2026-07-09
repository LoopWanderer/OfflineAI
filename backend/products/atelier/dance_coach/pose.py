"""pose.py -- MediaPipe pose landmarks + skeleton normalization (Task 6.6).

`01_PROJECT_DESIGN.md` §7.2 item 3 + `dev_phases/PHASE_6_ATELIER.md` Task 6.6:
"MediaPipe pose landmarks per frame from user video (upload or webcam recording)
and from a reference video; normalize skeletons (scale/translation, torso-
relative) so body size and framing don't matter". MediaPipe is CPU (~0 GPU) --
kept on the CPU, reusing the existing `dance_pose` MODEL_TABLE row (§7.3).

The module works in a REDUCED, named 13-keypoint skeleton (config.DANCE_KEYPOINTS
-- the joints that matter for per-limb feedback: nose, the shoulder/elbow/wrist
of each arm, the hip/knee/ankle of each leg). BlazePose emits 33 landmarks; the
real extractor projects them down to these 13 (config.DANCE_MEDIAPIPE_INDICES),
so the mock and the real path share ONE skeleton shape and everything downstream
(normalization, DTW, scoring, overlay -- all pure numpy) is identical.

**Mock / real split (`dev_phases/01_SANDBOX_WORKFLOW.md` §2).** Behind the
`component_mode("dance_pose")` switch -- but note the sandbox workflow's own line
(§3): "DTW + pose math (MediaPipe is CPU and pip-installable -- usually real in
the sandbox)". The pose *math* (normalization, distances) runs REAL in the
sandbox regardless. What is mocked is the per-frame landmark DETECTION, because
MediaPipe cannot find a skeleton on a synthetic clip (no real person):

  * ``RealMediaPipePose`` (written now, executed only in Phase 8): runs the
    MediaPipe Pose solution on each RGB frame and projects the 33 BlazePose
    landmarks to the module's 13. Import-lazy so the sandbox never needs
    mediapipe; a missing package raises a clear `MediaPipeModelMissingError`.
    Blind-authored from MediaPipe's documented interface; reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md).
  * ``MockPose`` (the sandbox default): NO mediapipe. It RECOVERS the skeleton
    from the synthetic demo/reference clips, which draw each keypoint as a
    saturated colored disc (config.DANCE_MARKER_COLORS) on black -- the mock
    finds each color's pixels per frame and takes their centroid. This is REAL
    pixel reading (the same "the mock reads real pixels" stance as the rPPG
    geometric ROI), so a KNOWN planted movement is genuinely recovered and the
    match/off scoring, per-limb feedback, and overlay are all provable in the
    sandbox. Real MediaPipe tracking of a recorded/uploaded human video is the
    one Phase-8 ledger row.

Both estimators honour the SAME `PoseEstimator` contract, frozen here so Phase 8
is a config flip plus debugging, not a rewrite. Frame DECODING (animated
GIF/WebP for the synthetic clips via Pillow; mp4/webm via OpenCV for real
uploads) is engine-agnostic and shared. All Python is OS-agnostic (`pathlib`).
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend import config, model_manager

log = logging.getLogger("offline_ai.atelier.dance_coach.pose")

# The fixed skeleton (indexes every array in the module).
KEYPOINTS: Tuple[str, ...] = tuple(config.DANCE_KEYPOINTS)
K: int = len(KEYPOINTS)
KP_INDEX: Dict[str, int] = {name: i for i, name in enumerate(KEYPOINTS)}
POSE_KEY: str = config.DANCE_POSE_KEY
PRODUCT_ID: str = config.DANCE_PRODUCT_ID

_ANIMATED_SUFFIXES = frozenset({".gif", ".webp", ".apng", ".png"})
_VIDEO_SUFFIXES = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".ogv"})


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class PoseError(RuntimeError):
    """Base class for everything this module raises."""


class MediaPipeModelMissingError(PoseError):
    """The real MediaPipe package is not installed. Only the REAL path raises
    this (Phase 8); the sandbox mock never needs it."""


class PoseExtractionError(PoseError, ValueError):
    """A clip could not be turned into a usable pose sequence (unreadable, too
    short, or -- in mock mode -- no trackable markers, e.g. a real webcam clip
    that carries none). Mapped to a clean 422 by the router."""


# ---------------------------------------------------------------------------
# The pose sequence (mock + real produce the same shape)
# ---------------------------------------------------------------------------


@dataclass
class PoseSequence:
    """One clip's tracked pose over time, in the module's 13-keypoint skeleton.

    * ``norm`` -- (T, K, 2) torso-normalized skeletons (translation + scale
      removed, so body size and framing don't matter). The DTW/scoring input.
    * ``vis``  -- (T, K) visibility in [0, 1] (0 == the joint was not tracked in
      that frame). Distances only count jointly-visible joints.
    * ``raw``  -- (T, K, 2) image-normalized coords in [0, 1] (x, y). Used to
      draw the skeleton back onto the frames for the overlay.
    * ``frames_rgb`` -- optional retained (downscaled) RGB frames for the overlay
      (only kept when `keep_frames=True`, e.g. for the user's attempt).
    """

    norm: np.ndarray            # (T, K, 2) float32
    vis: np.ndarray             # (T, K) float32
    raw: np.ndarray             # (T, K, 2) float32, image-normalized [0,1]
    fps: float
    backend: str                # "mock" | "real"
    width: int = 0
    height: int = 0
    frames_rgb: Optional[List[np.ndarray]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.norm.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "frames": self.n_frames,
            "fps": round(self.fps, 3),
            "duration_s": round(self.duration_s, 3),
            "backend": self.backend,
            "tracked_fraction": round(float(np.mean(self.vis > 0.5)), 3) if self.n_frames else 0.0,
        }


# ---------------------------------------------------------------------------
# Skeleton normalization (pure numpy -- runs REAL in the sandbox)
# ---------------------------------------------------------------------------

_L_SH, _R_SH = KP_INDEX["left_shoulder"], KP_INDEX["right_shoulder"]
_L_HIP, _R_HIP = KP_INDEX["left_hip"], KP_INDEX["right_hip"]
_TORSO_ANCHORS = (_L_SH, _R_SH, _L_HIP, _R_HIP)
_MIN_SCALE = 1e-3


def _frame_centre(points: np.ndarray, visible: np.ndarray) -> Optional[np.ndarray]:
    """A frame's torso centre -- the midpoint of the shoulder girdle and the hip
    girdle (each averaged over its visible joints), which stays stable when a
    single anchor drops. None when too few anchors are visible to place it."""
    shoulders = [i for i in (_L_SH, _R_SH) if visible[i]]
    hips = [i for i in (_L_HIP, _R_HIP) if visible[i]]
    sh = points[shoulders].mean(axis=0) if shoulders else None
    hp = points[hips].mean(axis=0) if hips else None
    if sh is not None and hp is not None:
        return (sh + hp) / 2.0
    if sh is not None:
        return sh
    if hp is not None:
        return hp
    return None


def _frame_scale(points: np.ndarray, visible: np.ndarray) -> float:
    """A frame's torso size (shoulder-centre -> hip-centre length), or 0 when the
    torso quad isn't fully visible."""
    if visible[_L_SH] and visible[_R_SH] and visible[_L_HIP] and visible[_R_HIP]:
        sh = (points[_L_SH] + points[_R_SH]) / 2.0
        hp = (points[_L_HIP] + points[_R_HIP]) / 2.0
        return float(np.linalg.norm(sh - hp))
    return 0.0


def normalize_skeleton(points: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Torso-relative normalization of ONE frame's skeleton (K, 2).

    Removes translation (re-centres on the torso centroid) and scale (divides by
    the torso height -- the shoulder-centre-to-hip-centre length, falling back to
    shoulder width, then to the visible-point spread), so two dancers of
    different size, distance, and framing map to the same coordinate frame.
    Invisible joints stay at the origin (their `vis` is 0, so distances skip
    them). `normalize_sequence` is preferred for a whole clip -- it uses a stable
    per-clip scale so a single dropped anchor frame can't distort the timeline."""
    points = np.asarray(points, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    visible = vis > 0.5

    centre = _frame_centre(points, visible)
    if centre is None:
        centre = points[visible].mean(axis=0) if visible.any() else np.zeros(2)

    scale = _frame_scale(points, visible)
    if scale < _MIN_SCALE and visible[_L_SH] and visible[_R_SH]:
        scale = float(np.linalg.norm(points[_L_SH] - points[_R_SH]))
    if scale < _MIN_SCALE and visible.sum() >= 2:
        pts = points[visible]
        scale = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if scale < _MIN_SCALE:
        scale = 1.0

    out = (points - centre) / scale
    out[~visible] = 0.0
    return out.astype(np.float32)


def normalize_sequence(raw: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Torso-relative normalization of a WHOLE clip (T, K, 2), robust to a
    transient dropped joint. Body size is constant, so the scale is a single
    per-clip value (the median torso height across frames where the torso quad is
    fully tracked); the centre is per-frame (a dancer moves through the frame),
    forward/backward-filled across frames whose torso is momentarily
    under-tracked. Invisible joints stay at the origin."""
    raw = np.asarray(raw, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    T = raw.shape[0]
    visible = vis > 0.5

    # Per-clip scale: median of the fully-tracked frames' torso heights.
    scales = [s for t in range(T) if (s := _frame_scale(raw[t], visible[t])) >= _MIN_SCALE]
    if scales:
        scale = float(np.median(scales))
    else:
        widths = [
            float(np.linalg.norm(raw[t, _L_SH] - raw[t, _R_SH]))
            for t in range(T) if visible[t, _L_SH] and visible[t, _R_SH]
        ]
        scale = float(np.median(widths)) if widths else 0.0
    if scale < _MIN_SCALE:
        scale = 1.0

    # Per-frame centre with temporal fill so a dropped anchor frame doesn't jump.
    centres: List[Optional[np.ndarray]] = [_frame_centre(raw[t], visible[t]) for t in range(T)]
    # forward fill
    last = None
    for t in range(T):
        if centres[t] is None:
            centres[t] = last
        else:
            last = centres[t]
    # backward fill any leading gap
    nxt = None
    for t in range(T - 1, -1, -1):
        if centres[t] is None:
            centres[t] = nxt
        else:
            nxt = centres[t]
    default_centre = raw[visible].mean(axis=0) if visible.any() else np.array([0.5, 0.5])

    out = np.zeros((T, K, 2), dtype=np.float32)
    for t in range(T):
        centre = centres[t] if centres[t] is not None else default_centre
        frame = (raw[t] - centre) / scale
        frame[~visible[t]] = 0.0
        out[t] = frame
    return out


# ---------------------------------------------------------------------------
# Frame decoding (engine-agnostic: Pillow for animated clips, OpenCV for video)
# ---------------------------------------------------------------------------


def _downscale_rgb(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscale an (H, W, 3) uint8 frame so its longer edge <= `max_edge`,
    preserving the marker colours (NEAREST) so mock recovery stays exact."""
    from PIL import Image

    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return frame
    scale = max_edge / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = Image.fromarray(frame).resize((new_w, new_h), Image.NEAREST)
    return np.asarray(img, dtype=np.uint8)


def _read_animated(path: Path, max_edge: int) -> Tuple[List[np.ndarray], float]:
    """Decode an animated GIF/WebP/PNG (the synthetic clips) to RGB frames + fps
    via Pillow -- no ffmpeg/OpenCV needed, so it runs in the pure sandbox."""
    from PIL import Image, ImageSequence

    frames: List[np.ndarray] = []
    durations_ms: List[float] = []
    with Image.open(path) as img:
        for frame in ImageSequence.Iterator(img):
            rgb = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            frames.append(_downscale_rgb(rgb, max_edge))
            durations_ms.append(float(frame.info.get("duration", 0) or 0))
    mean_ms = np.mean([d for d in durations_ms if d > 0]) if any(d > 0 for d in durations_ms) else 0.0
    fps = (1000.0 / mean_ms) if mean_ms > 0 else config.DANCE_DEFAULT_FPS
    return frames, float(fps)


def _read_video(path: Path, max_edge: int) -> Tuple[List[np.ndarray], float]:
    """Decode a real mp4/webm upload to RGB frames + fps via OpenCV. Import-lazy
    so the sandbox never needs cv2 loaded for the mock path; a clear error when
    it (or a codec) is absent."""
    try:
        import cv2  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise PoseExtractionError(
            "reading this video needs OpenCV (opencv-python-headless) with a codec "
            f"for its format -- install it on the production machine ({exc})"
        ) from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise PoseExtractionError("the video could not be opened for pose tracking")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: List[np.ndarray] = []
    hard_cap = max(1, config.DANCE_MAX_FRAMES) * 12
    try:
        while len(frames) < hard_cap:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(_downscale_rgb(np.asarray(rgb, dtype=np.uint8), max_edge))
    finally:
        capture.release()
    if fps <= 0:
        fps = config.DANCE_DEFAULT_FPS
    return frames, fps


def read_clip_frames(path: Path, *, max_edge: Optional[int] = None) -> Tuple[List[np.ndarray], float]:
    """Decode a clip file to `(frames_rgb, fps)`, decimating to
    `config.DANCE_MAX_FRAMES` so a long clip stays a bounded CPU/memory job.
    Chooses the decoder by suffix: animated image (Pillow) vs video (OpenCV)."""
    path = Path(path)
    if not path.is_file():
        raise PoseExtractionError(f"clip file not found: {path.name}")
    max_edge = int(max_edge or config.DANCE_FRAME_MAX_EDGE)
    suffix = path.suffix.lower()
    if suffix in _ANIMATED_SUFFIXES:
        frames, fps = _read_animated(path, max_edge)
    elif suffix in _VIDEO_SUFFIXES:
        frames, fps = _read_video(path, max_edge)
    else:
        # Unknown suffix: try Pillow (a mislabelled animated clip), then video.
        try:
            frames, fps = _read_animated(path, max_edge)
        except Exception:  # noqa: BLE001
            frames, fps = _read_video(path, max_edge)
    if not frames:
        raise PoseExtractionError("the clip contained no frames")

    # Decimate uniformly to the frame cap, scaling fps to keep the same duration.
    cap = max(1, config.DANCE_MAX_FRAMES)
    if len(frames) > cap:
        stride = int(np.ceil(len(frames) / cap))
        frames = frames[::stride]
        fps = fps / stride
    return frames, float(fps if fps > 0 else config.DANCE_DEFAULT_FPS)


# ===========================================================================
# The estimator contract (mock + real share it)
# ===========================================================================


class PoseEstimator(ABC):
    """The frozen interface the Model Manager drives and this module calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `estimate_frame`
    is the one per-frame operation -> the module's 13-keypoint skeleton as (K, 3)
    [x, y, visibility] with x, y image-normalized to [0, 1], or None when no pose
    was found in that frame."""

    backend: str = "?"    # "mock" | "real" -- set by subclass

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
    def estimate_frame(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Return this frame's skeleton as (K, 3) [x, y, visibility], or None."""


# ===========================================================================
# Mock estimator (sandbox / component_mode("dance_pose") == "mock")
# ===========================================================================


class MockPose(PoseEstimator):
    """Sandbox stand-in for MediaPipe. No mediapipe, no GPU. Recovers the
    skeleton from the synthetic clips' coloured markers (config.DANCE_MARKER_COLORS)
    by finding each colour's pixels and centroiding them -- real pixel reading of
    a KNOWN planted movement, so the whole match/score/overlay pipeline is
    provable in the sandbox. A clip with no markers (e.g. a real webcam clip in
    mock mode) yields all-missing frames -> a clear extraction error."""

    backend = "mock"

    def __init__(self) -> None:
        super().__init__()
        self._colors = np.array(config.DANCE_MARKER_COLORS, dtype=np.int16)  # (K,3)
        self._tol = int(config.DANCE_MARKER_COLOR_TOLERANCE)

    def _do_load(self) -> None:
        spec = config.MODEL_TABLE[POSE_KEY]
        log.info(
            "[mock dance_pose] 'loaded' %s (no mediapipe in mock mode; ~%.0fGB on "
            "the meter -- CPU pose)", spec.model_id, spec.vram_gb,
        )

    def _do_unload(self) -> None:
        log.info("[mock dance_pose] 'unloaded'")

    def estimate_frame(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        frame = np.asarray(frame_rgb, dtype=np.int16).copy()
        h, w = frame.shape[:2]
        # Blank the reserved timecode band (top rows) so the per-frame
        # anti-dedup stamp never masquerades as a marker.
        band = min(int(config.DANCE_TIMECODE_ROWS), h)
        if band > 0:
            frame[:band, :, :] = 0
        out = np.zeros((K, 3), dtype=np.float32)
        found_any = False
        for i in range(K):
            color = self._colors[i]
            dist = np.abs(frame - color).sum(axis=2)
            mask = dist < self._tol
            count = int(mask.sum())
            if count > 0:
                ys, xs = np.nonzero(mask)
                out[i, 0] = (xs.mean() + 0.5) / w
                out[i, 1] = (ys.mean() + 0.5) / h
                out[i, 2] = 1.0
                found_any = True
        return out if found_any else None


# ===========================================================================
# Real estimator (written now, executed in Phase 8)
# ===========================================================================


class RealMediaPipePose(PoseEstimator):  # pragma: no cover - real path, Phase 8
    """The real MediaPipe Pose path. Import-lazy so the sandbox never needs
    mediapipe; blind-authored from MediaPipe's documented `solutions.pose`
    interface and reconciled in Phase 8 (docs/DEFERRED_VERIFICATION.md). Projects
    the 33 BlazePose landmarks to the module's 13 (config.DANCE_MEDIAPIPE_INDICES).
    CPU only (~0 GPU), per the design ("MediaPipe is ~0 GPU; keep it CPU")."""

    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._pose = None
        self._indices = list(config.DANCE_MEDIAPIPE_INDICES)

    def _do_load(self) -> None:
        try:
            import mediapipe as mp
        except Exception as exc:  # noqa: BLE001
            raise MediaPipeModelMissingError(
                "MediaPipe is not installed. `pip install mediapipe` (CPU; add it to "
                "the wheelhouse) before flipping COMPONENT_MODE['dance_pose'] to "
                f"'real'. Underlying error: {exc}"
            ) from exc
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        log.info("MediaPipe Pose loaded (CPU, %s)", config.MODEL_TABLE[POSE_KEY].model_id)

    def _do_unload(self) -> None:
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:  # noqa: BLE001
                log.debug("MediaPipe Pose close failed (ignored)", exc_info=True)
        self._pose = None
        log.info("MediaPipe Pose unloaded")

    def estimate_frame(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        result = self._pose.process(np.asarray(frame_rgb, dtype=np.uint8))
        landmarks = getattr(result, "pose_landmarks", None)
        if landmarks is None:
            return None
        lm = landmarks.landmark
        out = np.zeros((K, 3), dtype=np.float32)
        for row, mp_index in enumerate(self._indices):
            point = lm[mp_index]
            out[row, 0] = float(point.x)
            out[row, 1] = float(point.y)
            out[row, 2] = float(getattr(point, "visibility", 1.0))
        return out


# ===========================================================================
# Estimator registry + Model-Manager integration
# ===========================================================================

_estimator: Optional[PoseEstimator] = None
_guard = threading.Lock()


def build_estimator() -> PoseEstimator:
    """Construct the mock or real estimator per `component_mode('dance_pose')`."""
    if config.component_mode("dance_pose") == "real":
        return RealMediaPipePose()
    return MockPose()


def get_estimator() -> PoseEstimator:
    """The app-wide pose estimator (created lazily, thread-safe)."""
    global _estimator
    with _guard:
        if _estimator is None:
            _estimator = build_estimator()
        return _estimator


def reset_estimator() -> None:
    """Drop the cached estimator (tests use this to flip modes cleanly)."""
    global _estimator
    with _guard:
        if _estimator is not None:
            try:
                _estimator.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_estimator: unload failed (ignored)", exc_info=True)
        _estimator = None


def register_with_manager(manager) -> None:
    """Register the pose estimator's in-process loader/unloader pair with the
    Model Manager (mirrors `tts.register_with_manager`). Idempotent."""
    manager.register_inprocess(
        POSE_KEY,
        loader=lambda spec: get_estimator().load(),
        unloader=lambda spec: get_estimator().unload(),
    )


def acquire(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Make the pose estimator resident under Dance Coach's product-scope through
    the Model Manager (the one-product-at-a-time rule unloads any OTHER product's
    models first; a within-module sibling -- the VLM or ACE-Step -- is swapped out
    first so pose tracking is the only Dance engine resident). ~0 GPU, but the
    acquire keeps the lazy-load + meter honest."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    register_with_manager(manager)
    status = manager.status()
    loaded = set(status["loaded_models"])
    siblings = loaded & (set(config.DANCE_ENGINE_KEYS) - {POSE_KEY})
    if status["active_product"] == product_id and siblings:
        log.info(
            "Dance Coach: swapping to pose tracking -- unloading %s first "
            "(one engine at a time, §7.1)", sorted(siblings),
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [POSE_KEY])


# ===========================================================================
# The high-level extraction entry point
# ===========================================================================


def extract_pose_sequence(
    clip_path: Path,
    *,
    keep_frames: bool = False,
    estimator: Optional[PoseEstimator] = None,
) -> PoseSequence:
    """Decode `clip_path`, run the estimator per frame, and return a normalized
    `PoseSequence`. Frames with no detected pose are held as all-invisible (so the
    timeline stays intact for DTW); an extraction with too few tracked frames
    raises `PoseExtractionError` (in mock mode this is the honest signal that the
    clip carried no markers -- e.g. a real webcam recording)."""
    est = estimator or get_estimator()
    est.load()
    frames, fps = read_clip_frames(clip_path)

    raw = np.zeros((len(frames), K, 2), dtype=np.float32)
    vis = np.zeros((len(frames), K), dtype=np.float32)
    tracked = 0
    for t, frame in enumerate(frames):
        result = est.estimate_frame(frame)
        if result is None:
            continue
        raw[t] = result[:, :2]
        vis[t] = result[:, 2]
        if float(result[:, 2].sum()) > 0:
            tracked += 1

    # Normalize the whole clip at once (stable per-clip scale, filled centre).
    norm = normalize_sequence(raw, vis)
    tracked_fraction = tracked / len(frames) if frames else 0.0
    if tracked < config.DANCE_MIN_TRACKED_FRAMES or tracked_fraction < config.DANCE_MIN_TRACKED_FRACTION:
        raise PoseExtractionError(
            f"could not track a pose in this clip ({tracked}/{len(frames)} frames "
            f"had a skeleton). "
            + (config.DANCE_MOCK_POSE_NOTE if est.backend == "mock" else
               "Make sure a person is clearly and fully visible in the frame.")
        )

    height, width = frames[0].shape[:2]
    return PoseSequence(
        norm=norm, vis=vis, raw=raw, fps=float(fps), backend=est.backend,
        width=int(width), height=int(height),
        frames_rgb=[f.copy() for f in frames] if keep_frames else None,
        meta={"tracked": tracked, "total": len(frames), "tracked_fraction": round(tracked_fraction, 3)},
    )
