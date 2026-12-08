"""compare.py -- DTW alignment, match score, per-limb feedback, overlay (Task 6.6).

`01_PROJECT_DESIGN.md` §7.2 item 3 + `dev_phases/PHASE_6_ATELIER.md` Task 6.6:
"DTW alignment of the two pose sequences, an overall match score (0-100), and
per-limb breakdown (arms/legs/torso timing + position deltas) rendered as simple
guidance ('left arm lags ~0.3s in the chorus'); overlay visualization: user
skeleton vs reference skeleton on the user video for playback".

Everything here is PURE NUMPY / Pillow -- it runs FOR REAL in the sandbox
(`dev_phases/01_SANDBOX_WORKFLOW.md` §3: "DTW + pose math ... usually real"). The
inputs are the normalized `PoseSequence`s from `pose.py`; nothing here loads a
model.

The honest framing is the whole point (the risk row "Dance/acting expert
critique -- not achievable; objective mirror + score only; say so"): this measures
geometric MATCH to a reference, not artistry. `config.DANCE_HONEST_NOTE` is
stamped on every report.

Pipeline:
  1. `dtw()` -- time-align the two skeleton sequences (Sakoe-Chiba banded DTW over
     a per-frame skeleton distance), returning the warp path + mean aligned cost.
  2. `score_match()` -- an overall 0-100 score from the mean aligned distance, plus
     a per-limb breakdown: each limb's aligned POSITION delta and its TIMING lag
     (cross-correlation of the limb's end-effector motion), turned into plain
     guidance ("Left arm lags ~0.3s, early in the routine").
  3. `render_overlay()` -- draw the user skeleton and the reference skeleton
     (re-seated onto the user's torso) over the user's frames, as an animated clip
     for playback.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend import config
from backend.products.atelier.dance_coach import pose as pose_mod

log = logging.getLogger("offline_ai.atelier.dance_coach.compare")

K = pose_mod.K
KP = pose_mod.KP_INDEX
_BIG = 1e6


# ---------------------------------------------------------------------------
# Per-frame skeleton distance
# ---------------------------------------------------------------------------


def skeleton_distance(
    a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray,
    *, joints: Optional[List[int]] = None,
) -> float:
    """Mean Euclidean distance between two normalized skeletons over the joints
    that are visible in BOTH frames (optionally restricted to `joints`). A frame
    pair with no jointly-visible joint returns a fixed penalty so DTW still has a
    finite, comparable cost."""
    idx = joints if joints is not None else list(range(K))
    idx = np.asarray(idx, dtype=int)
    both_visible = (va[idx] > 0.5) & (vb[idx] > 0.5)
    if not both_visible.any():
        return 1.0
    diff = a[idx][both_visible] - b[idx][both_visible]
    return float(np.sqrt((diff ** 2).sum(axis=1)).mean())


def _cost_matrix(
    user: pose_mod.PoseSequence, ref: pose_mod.PoseSequence,
    *, joints: Optional[List[int]] = None,
) -> np.ndarray:
    """The (Tu, Tr) per-frame distance matrix between the user and reference
    normalized skeletons."""
    tu, tr = user.n_frames, ref.n_frames
    cost = np.empty((tu, tr), dtype=np.float64)
    for i in range(tu):
        ai, vai = user.norm[i], user.vis[i]
        for j in range(tr):
            cost[i, j] = skeleton_distance(ai, ref.norm[j], vai, ref.vis[j], joints=joints)
    return cost


# ---------------------------------------------------------------------------
# DTW
# ---------------------------------------------------------------------------


@dataclass
class DTWResult:
    path: List[Tuple[int, int]]        # aligned (user_i, ref_j) pairs
    mean_distance: float               # mean per-step distance along the path
    cost_matrix: np.ndarray = field(repr=False, default=None)


def dtw(
    user: pose_mod.PoseSequence, ref: pose_mod.PoseSequence,
    *, band_fraction: Optional[float] = None, joints: Optional[List[int]] = None,
) -> DTWResult:
    """Banded DTW aligning the user sequence to the reference. The Sakoe-Chiba
    band (a fraction of the longer sequence) lets timing flex without the warp
    collapsing; the returned path is the monotonic frame correspondence and
    `mean_distance` the average per-step skeleton distance -- the score's input."""
    cost = _cost_matrix(user, ref, joints=joints)
    tu, tr = cost.shape
    band = band_fraction if band_fraction is not None else config.DANCE_DTW_BAND_FRACTION
    radius = int(math.ceil(max(band, 0.0) * max(tu, tr))) if band and band > 0 else max(tu, tr)
    radius = max(radius, abs(tu - tr) + 1)

    acc = np.full((tu + 1, tr + 1), np.inf, dtype=np.float64)
    acc[0, 0] = 0.0
    for i in range(1, tu + 1):
        # Keep j inside the band around the diagonal.
        j_center = (i - 1) * tr / max(tu, 1)
        j_lo = max(1, int(math.floor(j_center - radius)) + 1)
        j_hi = min(tr, int(math.ceil(j_center + radius)) + 1)
        for j in range(j_lo, j_hi + 1):
            best = min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
            acc[i, j] = cost[i - 1, j - 1] + best

    # Backtrace from (tu, tr).
    i, j = tu, tr
    path: List[Tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        candidates = (
            (acc[i - 1, j - 1], i - 1, j - 1),
            (acc[i - 1, j], i - 1, j),
            (acc[i, j - 1], i, j - 1),
        )
        _, i, j = min(candidates, key=lambda c: c[0])
    path.reverse()
    if not path:
        path = [(0, 0)]
    step_costs = [cost[pi, pj] for pi, pj in path]
    return DTWResult(path=path, mean_distance=float(np.mean(step_costs)), cost_matrix=cost)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def score_from_distance(distance: float) -> float:
    """Map a mean torso-normalized distance to a 0-100 match score via
    100 * exp(-distance / SCALE) -- a faithful attempt (small distance) scores
    high, an off attempt clearly lower. Rounded to a whole number."""
    scale = max(1e-6, config.DANCE_SCORE_DISTANCE_SCALE)
    score = 100.0 * math.exp(-max(0.0, distance) / scale)
    return round(max(0.0, min(100.0, score)), 1)


def _on_seconds_grid(signal: np.ndarray, fps: float, dt: float) -> np.ndarray:
    """Linear-resample a (T, D) signal sampled at `fps` onto a grid of `dt`
    seconds counted from the clip's first frame. The clip keeps its own
    duration: it is never stretched to the other clip's length (KI-060)."""
    t = signal.shape[0]
    if abs(fps * dt - 1.0) < 1e-9:
        return signal.astype(np.float64)
    src = np.arange(t, dtype=np.float64) / fps
    n = int(np.floor(src[-1] / dt + 1e-6)) + 1
    dst = np.arange(n, dtype=np.float64) * dt
    out = np.empty((n, signal.shape[1]), dtype=np.float64)
    for d in range(signal.shape[1]):
        out[:, d] = np.interp(dst, src, signal[:, d])
    return out


def _estimate_lag_s(
    user_sig: np.ndarray, ref_sig: np.ndarray, *,
    user_fps: float, ref_fps: float, max_lag_s: float,
    min_overlap: float, peak_margin: float,
) -> Tuple[float, float]:
    """Estimate how far the user's motion for one limb lags the reference, by
    cross-correlating their end-effector signals.
    Returns `(lag_seconds, motion_strength)`: positive lag == the user is BEHIND;
    `motion_strength` is the signal's variance so a near-static limb can be
    ignored (its lag is meaningless).

    Both signals go on one grid in SECONDS from each clip's first frame (step:
    the finer clip's frame time), so the lag is the absolute offset of the
    user's motion: a 0.5 s late start reads 0.5 s whatever the clips' lengths
    or frame rates (KI-060).

    Each candidate lag is scored by the Pearson correlation over the stretch
    both clips cover, so a stretch that shrinks with the lag doesn't drag the
    estimate toward zero (KI-094). A lag counts only when that stretch is at
    least `min_overlap` of the shorter clip. A repeating move correlates almost
    as well one repeat away, so of the correlation peaks within `peak_margin`
    of the best, the smallest shift wins."""
    dt = 1.0 / max(user_fps, ref_fps)
    u = _on_seconds_grid(user_sig, user_fps, dt)
    r = _on_seconds_grid(ref_sig, ref_fps, dt)
    nu, nr = u.shape[0], r.shape[0]
    centred = u - u.mean(axis=0)
    strength = float(np.sqrt((centred ** 2).sum(axis=1).mean()))
    min_n = max(2, int(math.ceil(min_overlap * min(nu, nr))))
    max_k = max(1, int(round(max_lag_s / dt)))
    corr: Dict[int, float] = {}
    for k in range(-max_k, max_k + 1):
        # user[t] vs ref[t - k]: positive k => user is delayed by k. Keep the
        # t where both exist: 0 <= t < nu and 0 <= t - k < nr.
        lo, hi = max(0, k), min(nu, nr + k)
        if hi - lo < min_n:
            continue
        a = u[lo:hi] - u[lo:hi].mean(axis=0)
        b = r[lo - k:hi - k] - r[lo - k:hi - k].mean(axis=0)
        denom = math.sqrt(float((a ** 2).sum()) * float((b ** 2).sum()))
        if denom < 1e-9:
            continue
        corr[k] = float((a * b).sum()) / denom
    if not corr:
        return 0.0, strength
    best = max(corr.values())
    # Peaks: lags scoring at least as well as both neighbours (the best is one).
    peaks = [
        k for k, c in corr.items()
        if c >= corr.get(k - 1, -np.inf) and c >= corr.get(k + 1, -np.inf)
    ]
    near_best = [k for k in peaks if corr[k] >= best - peak_margin]
    k = min(near_best, key=lambda k: (abs(k), -corr[k]))
    return k * dt, strength


# ---------------------------------------------------------------------------
# The match report
# ---------------------------------------------------------------------------


@dataclass
class LimbFeedback:
    limb: str
    label: str
    position_delta: float     # mean aligned distance over the limb's joints
    lag_s: float              # + == user behind the reference, - == ahead
    segment: str              # where the deviation is worst ("opening third"…)
    flagged: bool
    guidance: str

    def to_public(self) -> Dict[str, Any]:
        return {
            "limb": self.limb, "label": self.label,
            "position_delta": round(self.position_delta, 4),
            "lag_s": round(self.lag_s, 3), "segment": self.segment,
            "flagged": self.flagged, "guidance": self.guidance,
        }


@dataclass
class MatchReport:
    score: float
    mean_distance: float
    limbs: List[LimbFeedback]
    summary: str
    guidance: List[str]
    honest_note: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "mean_distance": round(self.mean_distance, 4),
            "limbs": [limb.to_public() for limb in self.limbs],
            "summary": self.summary,
            "guidance": list(self.guidance),
            "honest_note": self.honest_note,
            "meta": dict(self.meta),
        }


_SEGMENT_LABELS = ("opening third", "middle third", "final third")


def _worst_segment(per_step: List[float]) -> str:
    """Which third of the routine carries the largest deviation (a loose stand-in
    for the design doc's 'in the chorus')."""
    if not per_step:
        return _SEGMENT_LABELS[1]
    arr = np.asarray(per_step, dtype=np.float64)
    thirds = np.array_split(arr, 3)
    means = [float(t.mean()) if t.size else 0.0 for t in thirds]
    return _SEGMENT_LABELS[int(np.argmax(means))]


def _limb_signal(seq: pose_mod.PoseSequence, joint: int) -> np.ndarray:
    """The end-effector's normalized (x, y) trajectory -- the motion signal whose
    phase drives the timing-lag estimate."""
    return seq.norm[:, joint, :].astype(np.float64)


def _phrase_lag(lag_s: float) -> str:
    mag = abs(lag_s)
    if lag_s > 0:
        return f"lags ~{mag:.1f}s behind"
    return f"is ~{mag:.1f}s ahead"


def score_match(
    user: pose_mod.PoseSequence, ref: pose_mod.PoseSequence,
    *, band_fraction: Optional[float] = None,
) -> MatchReport:
    """Align, score, and build the per-limb feedback for a user attempt against a
    reference. The overall score comes from the full-body DTW; each limb also gets
    its own aligned position delta + a cross-correlation timing lag, turned into
    plain guidance."""
    overall = dtw(user, ref, band_fraction=band_fraction)
    score = score_from_distance(overall.mean_distance)

    fps = user.fps if user.fps > 0 else config.DANCE_DEFAULT_FPS
    ref_fps = ref.fps if ref.fps > 0 else config.DANCE_DEFAULT_FPS
    limbs: List[LimbFeedback] = []

    for limb, joint_names in config.DANCE_LIMB_GROUPS.items():
        joints = [KP[name] for name in joint_names]
        # Aligned position delta over this limb's joints (reuse the full-body warp
        # path so timing is already accounted for -- this is pure geometry).
        per_step = [
            skeleton_distance(user.norm[i], ref.norm[j], user.vis[i], ref.vis[j], joints=joints)
            for i, j in overall.path
        ]
        position_delta = float(np.mean(per_step)) if per_step else 0.0
        segment = _worst_segment(per_step)

        # Timing lag from the limb's end-effector motion (independent of the warp).
        end_joint = KP[config.DANCE_LIMB_END_EFFECTOR[limb]]
        user_sig = _limb_signal(user, end_joint)
        ref_sig = _limb_signal(ref, end_joint)
        lag_s, user_strength = _estimate_lag_s(
            user_sig, ref_sig, user_fps=fps, ref_fps=ref_fps, max_lag_s=config.DANCE_MAX_LAG_S,
            min_overlap=config.DANCE_LAG_MIN_OVERLAP, peak_margin=config.DANCE_LAG_PEAK_MARGIN,
        )
        # A timing lag is only meaningful when the limb genuinely MOVES in both the
        # reference (the target) and the attempt -- otherwise cross-correlating
        # near-static noise invents a phantom lag.
        ref_strength = float(np.sqrt(((ref_sig - ref_sig.mean(axis=0)) ** 2).sum(axis=1).mean()))
        if min(user_strength, ref_strength) < config.DANCE_LIMB_MOTION_MIN:
            lag_s = 0.0

        lag_flag = abs(lag_s) >= config.DANCE_MIN_REPORT_LAG_S
        delta_flag = position_delta >= config.DANCE_LIMB_DELTA_FLAG
        flagged = bool(lag_flag or delta_flag)

        label = config.DANCE_LIMB_LABELS[limb]
        if flagged:
            parts = []
            if lag_flag:
                parts.append(f"{_phrase_lag(lag_s)}")
            if delta_flag:
                parts.append("drifts from the reference position")
            text = f"{label} {' and '.join(parts)} ({segment})."
        else:
            text = f"{label} matches well."
        limbs.append(LimbFeedback(
            limb=limb, label=label, position_delta=position_delta, lag_s=lag_s,
            segment=segment, flagged=flagged, guidance=text,
        ))

    # Rank the flagged limbs worst-first so the UI (and the guidance list) leads
    # with the biggest miss.
    limbs.sort(key=lambda lf: (not lf.flagged, -(lf.position_delta + abs(lf.lag_s))))
    guidance = [lf.guidance for lf in limbs if lf.flagged]
    if not guidance:
        guidance.append("Great match -- every limb tracked the reference closely.")

    summary = _overall_summary(score)
    return MatchReport(
        score=score, mean_distance=overall.mean_distance, limbs=limbs,
        summary=summary, guidance=guidance, honest_note=config.DANCE_HONEST_NOTE,
        meta={
            "user_frames": user.n_frames, "ref_frames": ref.n_frames,
            "user_fps": round(user.fps, 3), "ref_fps": round(ref.fps, 3),
            "aligned_steps": len(overall.path), "backend": user.backend,
            "band_fraction": band_fraction if band_fraction is not None else config.DANCE_DTW_BAND_FRACTION,
        },
    )


def _overall_summary(score: float) -> str:
    if score >= 85:
        return "Strong match -- you're closely tracking the reference."
    if score >= 70:
        return "Good match -- a few limbs drift from the reference."
    if score >= 50:
        return "Partial match -- several limbs are off in timing or position."
    return "Low match -- the movement differs a lot from the reference."


# ===========================================================================
# Overlay visualization (user skeleton vs reference skeleton on the user video)
# ===========================================================================

_BONES = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
)
_USER_COLOR = (60, 200, 255)   # cyan-ish -- the user
_REF_COLOR = (255, 170, 40)    # amber -- the reference ("where your limbs should be")


def _frame_centre_scale(raw: np.ndarray, vis: np.ndarray) -> Tuple[np.ndarray, float]:
    """The torso centre (image coords) and scale for one frame -- used to re-seat
    the reference's torso-normalized skeleton onto the user's body."""
    anchors = [KP["left_shoulder"], KP["right_shoulder"], KP["left_hip"], KP["right_hip"]]
    visible = [a for a in anchors if vis[a] > 0.5]
    if len(visible) >= 2:
        centre = raw[visible].mean(axis=0)
    elif (vis > 0.5).any():
        centre = raw[vis > 0.5].mean(axis=0)
    else:
        centre = np.array([0.5, 0.5])
    scale = 0.0
    if vis[KP["left_shoulder"]] > 0.5 and vis[KP["right_shoulder"]] > 0.5 \
            and vis[KP["left_hip"]] > 0.5 and vis[KP["right_hip"]] > 0.5:
        sh = (raw[KP["left_shoulder"]] + raw[KP["right_shoulder"]]) / 2.0
        hp = (raw[KP["left_hip"]] + raw[KP["right_hip"]]) / 2.0
        scale = float(np.linalg.norm(sh - hp))
    if scale < 1e-3:
        scale = 0.25
    return centre, scale


def _draw_skeleton(draw, points_img: np.ndarray, vis: np.ndarray, color, w: int, h: int, radius: int) -> None:
    pts = [(int(points_img[j, 0] * w), int(points_img[j, 1] * h)) for j in range(K)]
    for a, b in _BONES:
        ia, ib = KP[a], KP[b]
        if vis[ia] > 0.5 and vis[ib] > 0.5:
            draw.line([pts[ia], pts[ib]], fill=color, width=2)
    for j in range(K):
        if vis[j] > 0.5:
            x, y = pts[j]
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=color, width=2)


def render_overlay(
    user: pose_mod.PoseSequence, ref: pose_mod.PoseSequence, dtw_result: DTWResult,
    out_path: Path, *, fps: Optional[float] = None,
) -> Path:
    """Draw the user skeleton (its actual tracked pixels) and the reference
    skeleton (re-seated onto the user's torso via each frame's centre+scale, so it
    reads as "where your limbs should be") over the user's frames, as an animated
    GIF for playback. Falls back to a neutral canvas when the user frames were not
    retained."""
    from PIL import Image, ImageDraw

    # Map each user frame -> an aligned reference frame from the DTW path.
    ref_for_user: Dict[int, int] = {}
    for i, j in dtw_result.path:
        ref_for_user[i] = j  # last write wins -> the latest aligned ref frame

    tu = user.n_frames
    have_frames = user.frames_rgb is not None and len(user.frames_rgb) == tu
    if have_frames:
        h, w = user.frames_rgb[0].shape[:2]
    else:
        w = h = min(config.DANCE_OVERLAY_MAX_EDGE, max(user.width, 240) or 288)
    radius = max(3, int(config.DANCE_MARKER_RADIUS))

    frames: List[Image.Image] = []
    for i in range(tu):
        if have_frames:
            img = Image.fromarray(user.frames_rgb[i]).convert("RGB")
            # Dim the underlying frame so the skeletons read clearly.
            img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.35)
        else:
            img = Image.new("RGB", (w, h), (18, 18, 22))
        draw = ImageDraw.Draw(img)

        # Reference skeleton re-seated onto the user's torso this frame.
        centre, scale = _frame_centre_scale(user.raw[i], user.vis[i])
        j = ref_for_user.get(i, min(i, ref.n_frames - 1))
        ref_img = ref.norm[j] * scale + centre
        _draw_skeleton(draw, ref_img, ref.vis[j], _REF_COLOR, w, h, radius)
        # User skeleton at its actual tracked position.
        _draw_skeleton(draw, user.raw[i], user.vis[i], _USER_COLOR, w, h, radius)
        frames.append(img)

    duration_ms = max(1, int(round(1000.0 / float(fps or user.fps or config.DANCE_DEFAULT_FPS))))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() != ".gif":
        out_path = out_path.with_suffix(".gif")
    frames[0].save(
        out_path, format="GIF", save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0, disposal=2, optimize=False,
    )
    return out_path
