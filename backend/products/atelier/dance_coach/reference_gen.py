"""reference_gen.py -- reference sources for Dance Coach (Task 6.6).

`01_PROJECT_DESIGN.md` §7.2 item 3 + `dev_phases/PHASE_6_ATELIER.md` Task 6.6:
"reference sources: user-uploaded dance video (primary), plus OPTIONAL
MimicMotion generation of a reference clip from a pose sequence (capability-gated
pack)". Two jobs live here:

1. **The primary source -- an uploaded dance video.** `build_reference()` runs the
   shared pose extractor (`pose.extract_pose_sequence`) over the upload and
   returns the normalized `PoseSequence` the attempt is scored against. Nothing
   new is loaded beyond the CPU pose estimator.

2. **The OPTIONAL source -- MimicMotion.** Generate a reference *clip* from a pose
   sequence, capability-gated exactly like the Wedding MuseTalk / Storyforge Wan
   packs: mock mode renders a representative marker clip so the whole flow is
   demoable in the sandbox; real mode needs the MimicMotion weights. No new
   MODEL_TABLE row is added (the real MimicMotion Model-Manager integration is a
   Phase-8 ledger item, docs/DEFERRED_VERIFICATION.md).

To make the pick-reference -> record-attempt -> score loop demoable in the
sandbox WITHOUT a camera or MediaPipe, this module also holds a small library of
parametric SIMPLE movements (config.DANCE_DEMO_MOVEMENTS) and a synthesizer that
renders a pose sequence to an animated marker clip (the format the mock pose
estimator recovers, `pose.MockPose`). The same synthesizer backs the MimicMotion
mock and the test/demo "matching vs off" clips: `make_attempt_clip()` can plant a
deliberate limb lag + offset so the off attempt scores clearly lower and the
per-limb feedback names the planted limb.

All Python is OS-agnostic (`pathlib`, Pillow only -- no ffmpeg/OpenCV needed for
the synthetic clips).
"""

from __future__ import annotations

import logging
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend import config
from backend.products.atelier.dance_coach import pose as pose_mod

log = logging.getLogger("offline_ai.atelier.dance_coach.reference_gen")

K = pose_mod.K
KEYPOINTS = pose_mod.KEYPOINTS
KP = pose_mod.KP_INDEX
ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ReferenceError(RuntimeError):
    """Base class for everything this module raises."""


class UnknownMovementError(ReferenceError, ValueError):
    """A movement id outside config.DANCE_DEMO_MOVEMENTS."""


class MimicMotionUnavailableError(ReferenceError):
    """MimicMotion reference generation was requested but the pack is not
    available (the capability gate) -- mapped to a clean 409 by the router."""


class MimicMotionModelMissingError(ReferenceError):
    """The real MimicMotion package/weights are not installed. Only the REAL path
    raises this (Phase 8); the sandbox mock never needs them."""


# ===========================================================================
# The parametric SIMPLE-movement library (pure numpy -> image-normalized poses)
# ===========================================================================
# A movement is a function of phase in [0, 1) that returns one frame's skeleton in
# image-normalized coords (x, y in [0, 1], y down). Every joint moves continuously
# so the mock clip's frames all differ and the per-limb timing signal is real.

# The neutral standing figure (centred, facing the camera).
_BASE_POSE: Dict[str, Tuple[float, float]] = {
    "nose": (0.50, 0.12),
    "left_shoulder": (0.40, 0.30),
    "right_shoulder": (0.60, 0.30),
    "left_elbow": (0.36, 0.45),
    "right_elbow": (0.64, 0.45),
    "left_wrist": (0.34, 0.60),
    "right_wrist": (0.66, 0.60),
    "left_hip": (0.44, 0.58),
    "right_hip": (0.56, 0.58),
    "left_knee": (0.43, 0.76),
    "right_knee": (0.57, 0.76),
    "left_ankle": (0.43, 0.93),
    "right_ankle": (0.57, 0.93),
}


# The torso anchors the normalization frame is built from -- never perturbed, so
# a planted limb error stays local and doesn't rescale the whole skeleton.
_TORSO_ANCHOR_NAMES = frozenset({"left_shoulder", "right_shoulder", "left_hip", "right_hip"})


def _base_array() -> np.ndarray:
    return np.array([_BASE_POSE[name] for name in KEYPOINTS], dtype=np.float64)


def _arm_raise(phase: float) -> np.ndarray:
    """Both arms raise overhead and lower, twice per cycle -- strong vertical
    wrist/elbow motion (a clean per-arm timing signal)."""
    pts = _base_array()
    a = (1.0 - math.cos(2 * math.pi * phase)) / 2.0  # 0..1..0
    for side, sx in (("left", -1.0), ("right", 1.0)):
        pts[KP[f"{side}_wrist"]] = (0.50 + sx * (0.16 - 0.10 * a), 0.60 - 0.42 * a)
        pts[KP[f"{side}_elbow"]] = (0.50 + sx * (0.14 - 0.05 * a), 0.45 - 0.20 * a)
    return pts


def _side_step(phase: float) -> np.ndarray:
    """Step side to side with opposite arm swings -- torso + leg motion."""
    pts = _base_array()
    shift = 0.08 * math.sin(2 * math.pi * phase)
    pts[:, 0] += shift
    swing = 0.06 * math.sin(2 * math.pi * phase)
    pts[KP["left_wrist"], 0] += swing
    pts[KP["right_wrist"], 0] += swing
    # The trailing ankle lifts a touch on each step.
    lift = 0.05 * max(0.0, math.sin(2 * math.pi * phase))
    pts[KP["right_ankle"], 1] -= lift
    lift2 = 0.05 * max(0.0, -math.sin(2 * math.pi * phase))
    pts[KP["left_ankle"], 1] -= lift2
    return pts


def _squat(phase: float) -> np.ndarray:
    """Bend into a squat and reach the arms forward -- vertical hip/knee motion +
    arm extension."""
    pts = _base_array()
    d = (1.0 - math.cos(2 * math.pi * phase)) / 2.0  # 0..1..0
    for name in ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        pts[KP[name], 1] += 0.12 * d
    for name in ("left_knee", "right_knee"):
        pts[KP[name], 1] += 0.05 * d
    for side, sx in (("left", -1.0), ("right", 1.0)):
        pts[KP[f"{side}_wrist"]] = (0.50 + sx * 0.05, 0.52 - 0.06 * d)
        pts[KP[f"{side}_elbow"]] = (0.50 + sx * 0.10, 0.48 - 0.02 * d)
    return pts


_MOVEMENTS: Dict[str, Callable[[float], np.ndarray]] = {
    "arm_raise": _arm_raise,
    "side_step": _side_step,
    "squat": _squat,
}


def movement_points(
    movement_id: str,
    *,
    n_frames: int = 24,
    cycles: float = 2.0,
) -> np.ndarray:
    """The ground-truth image-normalized pose sequence (T, K, 2) for a movement --
    the reference the attempt is compared against (and what the synthesizer draws)."""
    fn = _MOVEMENTS.get(movement_id)
    if fn is None:
        raise UnknownMovementError(
            f"unknown movement '{movement_id}' -- must be one of {sorted(_MOVEMENTS)}"
        )
    n_frames = max(config.DANCE_MIN_TRACKED_FRAMES + 2, int(n_frames))
    seq = np.empty((n_frames, K, 2), dtype=np.float64)
    for t in range(n_frames):
        phase = (t / n_frames) * cycles
        seq[t] = fn(phase % 1.0)
    return seq


# ---------------------------------------------------------------------------
# Perturbation (planting a deliberate limb error for the "off" attempt)
# ---------------------------------------------------------------------------


def perturb_points(
    points: np.ndarray,
    *,
    limb: str = "left_arm",
    lag_frames: int = 3,
    offset: Tuple[float, float] = (0.10, 0.06),
    jitter: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Return a copy of `points` (T, K, 2) with ONE limb deliberately off: its
    joints are delayed by `lag_frames` (sampled from earlier in time, edge-held)
    and shifted by `offset`. Used to build the "deliberately off" attempt so the
    score drops and the per-limb feedback names `limb`. `jitter` adds small
    reproducible noise to ALL joints (a realistic "good but not identical" take)."""
    out = np.array(points, dtype=np.float64, copy=True)
    T = out.shape[0]
    if jitter > 0:
        rng = np.random.default_rng(seed)
        out += rng.normal(0.0, jitter, size=out.shape)
    if lag_frames or any(offset):
        # Perturb only the limb's FREE joints (elbow/wrist, knee/ankle), not the
        # torso anchors (shoulders/hips) it shares with the normalization frame --
        # otherwise moving a shoulder would rescale the whole skeleton and smear
        # the planted error across every limb. This is also more realistic: a
        # wrong arm is the elbow/wrist off, the shoulder roughly in place.
        joints = [n for n in config.DANCE_LIMB_GROUPS.get(limb, ()) if n not in _TORSO_ANCHOR_NAMES]
        for name in joints:
            j = KP[name]
            delayed_idx = np.clip(np.arange(T) - int(lag_frames), 0, T - 1)
            out[:, j, :] = out[delayed_idx, j, :]
            out[:, j, 0] += offset[0]
            out[:, j, 1] += offset[1]
    return np.clip(out, 0.02, 0.98)


# ===========================================================================
# Clip synthesizer -- render a pose sequence to an animated marker clip
# ===========================================================================
# The output is an animated GIF the browser plays as an <img> AND the mock pose
# estimator (`pose.MockPose`) recovers frame by frame: each keypoint is a
# saturated coloured disc (config.DANCE_MARKER_COLORS) on black. A per-frame
# "timecode" pixel in the reserved top band keeps every frame unique so Pillow's
# encoder does not collapse a held pose (the extractor blanks that band).


def synthesize_pose_clip(
    points: np.ndarray,
    out_path: Path,
    *,
    fps: float = config.DANCE_DEFAULT_FPS,
    size: int = 288,
    draw_skeleton: bool = True,
) -> Path:
    """Render `points` (T, K, 2 image-normalized) to an animated GIF of coloured
    joint markers at `out_path`, returning the path. Optional faint skeleton bones
    make the clip legible to a human without disturbing marker recovery (bones are
    drawn in a dim grey the colour-tolerance rejects)."""
    from PIL import Image, ImageDraw

    points = np.asarray(points, dtype=np.float64)
    T = points.shape[0]
    w = h = int(size)
    radius = int(config.DANCE_MARKER_RADIUS)
    band = int(config.DANCE_TIMECODE_ROWS)
    colors = config.DANCE_MARKER_COLORS
    bones = (
        ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
        ("nose", "left_shoulder"), ("nose", "right_shoulder"),
    )
    frames: List[Image.Image] = []
    for t in range(T):
        img = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        px = [(int(points[t, j, 0] * w), int(points[t, j, 1] * h)) for j in range(K)]
        if draw_skeleton:
            for a, b in bones:
                draw.line([px[KP[a]], px[KP[b]]], fill=(30, 30, 30), width=2)
        for j in range(K):
            x, y = px[j]
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=colors[j])
        # Re-draw the torso anchors (shoulders + hips) LAST so a limb marker
        # crossing them can never fully occlude one -- keeping the normalization's
        # scale/centre anchors always recoverable.
        for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
            j = KP[name]
            x, y = px[j]
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=colors[j])
        # Timecode: a single white pixel whose position encodes t, inside the
        # reserved top band (blanked by the extractor) -- guarantees frame
        # uniqueness so the encoder never drops a held frame.
        tc_row = min(band - 1, (t // w)) if band > 0 else 0
        tc_col = t % w
        if band > 0:
            img.putpixel((tc_col, tc_row), (255, 255, 255))
        frames.append(img)

    duration_ms = max(1, int(round(1000.0 / float(fps or config.DANCE_DEFAULT_FPS))))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() != ".gif":
        out_path = out_path.with_suffix(".gif")
    frames[0].save(
        out_path, format="GIF", save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0, disposal=2, optimize=False,
    )
    return out_path


def make_reference_clip(
    movement_id: str,
    out_path: Path,
    *,
    n_frames: int = 24,
    cycles: float = 2.0,
    fps: float = config.DANCE_DEFAULT_FPS,
    size: int = 288,
) -> Path:
    """Render a clean reference clip for a demo movement (the target to match)."""
    points = movement_points(movement_id, n_frames=n_frames, cycles=cycles)
    return synthesize_pose_clip(points, out_path, fps=fps, size=size)


def make_attempt_clip(
    movement_id: str,
    out_path: Path,
    *,
    quality: str = "good",
    n_frames: int = 24,
    cycles: float = 2.0,
    fps: float = config.DANCE_DEFAULT_FPS,
    size: int = 288,
    limb: str = "left_arm",
    lag_frames: int = 4,
    offset_mag: Tuple[float, float] = (0.14, 0.10),
    seed: int = 7,
) -> Dict[str, Any]:
    """Render an ATTEMPT clip for a demo movement. `quality="good"` is a faithful
    take (small realistic jitter -> a high score); `quality="off"` plants a
    deliberate `limb` lag + positional offset -> a clearly lower score whose
    per-limb feedback names `limb`. The offset pushes the limb OUTWARD (away from
    the body centre) so the displaced markers never overlap another limb's markers
    and corrupt its recovery. Returns the path + the planted metadata (tests
    assert the feedback points at it)."""
    points = movement_points(movement_id, n_frames=n_frames, cycles=cycles)
    # Outward direction: left limbs shift further left (-x), right limbs right (+x),
    # everything shifts down (+y). Keeps the planted error on `limb` alone.
    sign_x = -1.0 if limb.startswith("left") else (1.0 if limb.startswith("right") else -1.0)
    offset = (sign_x * abs(offset_mag[0]), abs(offset_mag[1]))
    if quality == "off":
        perturbed = perturb_points(
            points, limb=limb, lag_frames=lag_frames, offset=offset, jitter=0.004, seed=seed
        )
        planted = {"limb": limb, "lag_frames": lag_frames, "lag_s": round(lag_frames / float(fps), 3),
                   "offset": list(offset)}
    else:
        perturbed = perturb_points(points, limb=limb, lag_frames=0, offset=(0.0, 0.0),
                                   jitter=0.006, seed=seed)
        planted = {}
    path = synthesize_pose_clip(perturbed, out_path, fps=fps, size=size)
    return {"path": path, "quality": quality, "planted": planted, "movement": movement_id}


# ===========================================================================
# The primary reference source -- an uploaded dance video
# ===========================================================================


def build_reference(
    clip_path: Path,
    *,
    estimator=None,
    keep_frames: bool = False,
) -> pose_mod.PoseSequence:
    """Extract the reference pose sequence from an uploaded/generated clip. The
    primary reference source (§7.2 item 3); nothing new loads beyond the CPU pose
    estimator. Raises `pose.PoseExtractionError` when the clip can't be tracked."""
    return pose_mod.extract_pose_sequence(clip_path, keep_frames=keep_frames, estimator=estimator)


# ===========================================================================
# OPTIONAL MimicMotion reference generation (capability-gated pack)
# ===========================================================================


@dataclass
class MimicMotionResult:
    """One generated reference clip: the animated clip bytes + the facts the
    UI/tests read."""

    clip_bytes: bytes
    mime: str
    filename: str
    fps: float
    frames: int
    backend: str          # "mock" | "real"
    movement: str
    meta: Dict[str, Any] = field(default_factory=dict)


class MimicMotionEngine(ABC):
    """The frozen interface for MimicMotion reference-clip generation (mock +
    real share it). `generate` turns a pose sequence into a reference clip."""

    backend: str = "?"

    @abstractmethod
    def generate(
        self, points: np.ndarray, movement_id: str, out_path: Path, *,
        fps: float, size: int, on_progress: Optional[ProgressCb] = None,
    ) -> MimicMotionResult: ...


class MockMimicMotion(MimicMotionEngine):
    """Sandbox stand-in for MimicMotion. No torch, no weights. Renders a
    representative reference clip from the pose sequence via the shared marker
    synthesizer (the mock pose estimator can then recover it), so the generate ->
    reference -> score flow is demoable in the sandbox. Real MimicMotion video
    fidelity + mp4 output are Phase-8 ledger rows."""

    backend = "mock"

    def generate(
        self, points: np.ndarray, movement_id: str, out_path: Path, *,
        fps: float, size: int, on_progress: Optional[ProgressCb] = None,
    ) -> MimicMotionResult:
        progress = on_progress or _noop_progress
        progress(0.2, "Generating a reference clip (MimicMotion)…")
        path = synthesize_pose_clip(points, out_path, fps=fps, size=size)
        data = Path(path).read_bytes()
        progress(1.0, "Reference clip ready")
        log.info(
            "[mock mimicmotion] rendered representative reference clip for '%s' "
            "(%d frames @ %.1ffps)", movement_id, points.shape[0], fps,
        )
        return MimicMotionResult(
            clip_bytes=data, mime="image/gif", filename=Path(path).name, fps=float(fps),
            frames=int(points.shape[0]), backend="mock", movement=movement_id,
            meta={"representative": True, "note": config.DANCE_MIMICMOTION_MOCK_NOTE},
        )


class RealMimicMotion(MimicMotionEngine):  # pragma: no cover - real path, Phase 8
    """The real MimicMotion path (tencent/MimicMotion). Import-lazy so the sandbox
    never needs torch/mimicmotion; blind-authored and reconciled in Phase 8
    (docs/DEFERRED_VERIFICATION.md). A missing package/weights raises a clear
    `MimicMotionModelMissingError`."""

    backend = "real"

    def generate(
        self, points: np.ndarray, movement_id: str, out_path: Path, *,
        fps: float, size: int, on_progress: Optional[ProgressCb] = None,
    ) -> MimicMotionResult:
        try:
            import torch  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise MimicMotionModelMissingError(
                "MimicMotion is not installed. Install the MimicMotion package + a "
                "torch CUDA build and fetch the weights (optional pack) before "
                f"enabling reference generation. Underlying error: {exc}"
            ) from exc
        if not mimicmotion_weights_present():
            raise MimicMotionModelMissingError(
                f"MimicMotion weights are missing under "
                f"'{config.DANCE_MIMICMOTION_WEIGHTS_DIR}' -- fetch the optional pack first."
            )
        # Phase-8 reconciliation: drive MimicMotion (a driving pose sequence + a
        # reference frame -> a dancing video). The contract is frozen here.
        raise MimicMotionModelMissingError(
            "the real MimicMotion render path is reconciled in Phase 8 "
            "(docs/DEFERRED_VERIFICATION.md); it is never exercised in the sandbox"
        )


_mimic_engine: Optional[MimicMotionEngine] = None
_mimic_guard = threading.Lock()


def build_mimic_engine() -> MimicMotionEngine:
    if config.component_mode("dance_pose") == "real" and config.EXECUTION_MODE == "real":
        return RealMimicMotion()
    return MockMimicMotion()


def get_mimic_engine() -> MimicMotionEngine:
    global _mimic_engine
    with _mimic_guard:
        if _mimic_engine is None:
            _mimic_engine = build_mimic_engine()
        return _mimic_engine


def reset_mimic_engine() -> None:
    global _mimic_engine
    with _mimic_guard:
        _mimic_engine = None


def mimicmotion_weights_present() -> bool:
    """True iff the MimicMotion weights are installed under the HF hub cache (the
    real-mode half of the capability gate; mirrors the MuseTalk probe)."""
    root = config.DANCE_MIMICMOTION_WEIGHTS_DIR
    if not root.exists():
        return False
    repo_dir = "models--" + config.DANCE_MIMICMOTION_MODEL_ID.replace("/", "--")
    return (root / repo_dir).exists()


def mimicmotion_capability() -> Dict[str, Any]:
    """Whether MimicMotion reference generation should be OFFERED, and why -- the
    gate that lets the feature degrade gracefully when the optional pack is absent
    (same shape as the Wedding talking-photo / Storyforge video gates). The rest
    of Dance Coach works without it: upload your own reference video."""
    mode = config.EXECUTION_MODE
    if not config.DANCE_MIMICMOTION_ENABLED:
        return {"available": False, "installed": mimicmotion_weights_present(), "mode": mode,
                "reason": "MimicMotion reference generation is disabled by configuration."}
    if config.EXECUTION_MODE != "real":
        return {"available": True, "installed": False, "mode": "mock",
                "reason": config.DANCE_MIMICMOTION_MOCK_NOTE}
    if not mimicmotion_weights_present():
        return {"available": False, "installed": False, "mode": "real",
                "reason": config.DANCE_MIMICMOTION_NOTE}
    return {"available": True, "installed": True, "mode": "real",
            "reason": "MimicMotion ready."}


def generate_reference_clip(
    movement_id: str,
    out_path: Path,
    *,
    n_frames: int = 24,
    cycles: float = 2.0,
    fps: float = config.DANCE_DEFAULT_FPS,
    size: int = 288,
    on_progress: Optional[ProgressCb] = None,
) -> MimicMotionResult:
    """Generate a reference clip for a demo movement via MimicMotion (capability-
    gated). Raises `MimicMotionUnavailableError` when the pack is not available."""
    cap = mimicmotion_capability()
    if not cap.get("available"):
        raise MimicMotionUnavailableError(str(cap.get("reason", config.DANCE_MIMICMOTION_NOTE)))
    points = movement_points(movement_id, n_frames=n_frames, cycles=cycles)
    return get_mimic_engine().generate(
        points, movement_id, out_path, fps=fps, size=size, on_progress=on_progress
    )
