"""estimate.py -- the POS heart-rate estimator + quality gate + waveform plot.

`01_PROJECT_DESIGN.md` §4.2 "rPPG (rPPG-Toolbox, POS)" + the risk row "rPPG
accuracy -- light/motion-sensitive; not medical; wellness/novelty only; say so".
Given the per-frame RGB trace + quality metrics `roi.py` produced, this module:

  1. runs **POS** (Plane-Orthogonal-to-Skin, Wang et al. 2017) -- a faithful,
     dependency-light vendored port of the rPPG-Toolbox `POS_WANG`
     implementation (github.com/ubicomplab/rPPG-Toolbox, MIT). POS is a
     deterministic signal-processing algorithm, NOT a neural network, so it runs
     **for real, CPU-only, in the sandbox** -- there is nothing to mock here;
  2. detrends (smoothness-priors, Tarvainen 2002) + bandpass-filters the pulse
     signal to the plausible human band and reads the BPM off its spectral peak;
  3. **gates on signal quality** (coverage / motion / lighting / spectral SNR)
     so a shaky or badly-lit clip returns an honest "unreliable -- retry with
     steady lighting and stillness" result INSTEAD of a bogus number (the task's
     "basic signal-quality checks ... instead of a bogus number");
  4. renders the filtered pulse **waveform to a PNG with matplotlib**
     (server-side, headless "Agg" backend) so the frontend stays dependency-free.

Everything here is pure numpy + scipy + matplotlib on the CPU -- zero VRAM,
identical on the Linux sandbox and the Windows production box. scipy/matplotlib
are imported lazily with graceful numpy fallbacks (a pure-FFT bandpass, a linear
detrend) so a minimal install still produces a result.
"""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from backend import config
from backend.products.image_studio.rppg.roi import ROISignal

log = logging.getLogger("offline_ai.image_studio.rppg")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class RPPGResult:
    """One estimate. `reliable` gates whether `bpm` is reported (None when the
    quality checks fail -- the honest "no bogus number" outcome). `waveform` +
    `times` are the filtered pulse for the plot; `quality` carries the per-check
    values the UI shows; `plot_png` is the matplotlib PNG (always produced)."""

    reliable: bool
    bpm: Optional[float]
    fps: float
    snr_db: float
    waveform: np.ndarray
    times: np.ndarray
    quality: Dict[str, object]
    backend: str
    reason: Optional[str] = None
    plot_png: bytes = b""
    meta: Dict[str, object] = field(default_factory=dict)

    def to_public(self) -> Dict[str, object]:
        """The JSON-safe summary the job meta carries (arrays excluded -- the
        waveform lives in the PNG)."""
        return {
            "reliable": bool(self.reliable),
            "bpm": None if self.bpm is None else round(float(self.bpm), 1),
            "fps": round(float(self.fps), 2),
            # snr can be +/-inf (empty band / zero noise floor) -> JSON-null it.
            "snr_db": round(float(self.snr_db), 2) if math.isfinite(self.snr_db) else None,
            "backend": self.backend,
            "reason": self.reason,
            "quality": self.quality,
        }


# ---------------------------------------------------------------------------
# POS (Wang et al. 2017) -- faithful vendored rPPG-Toolbox POS_WANG
# ---------------------------------------------------------------------------


def pos_pulse(rgb: np.ndarray, fps: float, window_s: Optional[float] = None) -> np.ndarray:
    """The POS projection (Plane-Orthogonal-to-Skin), a faithful port of
    rPPG-Toolbox `POS_WANG` (MIT). `rgb` is the (N, 3) per-frame mean RGB trace;
    returns the length-N raw pulse signal H (before detrend/bandpass). Pure
    numpy -- runs identically in mock and real mode."""
    window_s = config.RPPG_POS_WINDOW_S if window_s is None else window_s
    rgb = np.asarray(rgb, dtype=np.float64)
    n_frames = rgb.shape[0]
    H = np.zeros(n_frames, dtype=np.float64)
    step = int(math.ceil(window_s * fps))
    if step < 2 or n_frames < step:
        # Too short to run the windowed projection -- fall back to the chrominance
        # projection over the whole clip (still POS's linear combination).
        step = n_frames
    for n in range(n_frames):
        m = n - step
        if m < 0:
            continue
        window = rgb[m:n, :]  # (step, 3)
        mu = np.mean(window, axis=0)
        mu[mu == 0] = 1e-9
        normed = (window / mu).T  # (3, step) -- temporal normalisation
        # POS's fixed projection onto the plane orthogonal to skin tone.
        proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]]) @ normed  # (2, step)
        std0 = np.std(proj[0, :])
        std1 = np.std(proj[1, :]) or 1e-9
        h = proj[0, :] + (std0 / std1) * proj[1, :]
        h = h - np.mean(h)
        H[m:n] += h
    return H


# ---------------------------------------------------------------------------
# Detrend + bandpass (scipy with numpy fallbacks)
# ---------------------------------------------------------------------------


def detrend(signal: np.ndarray, lam: Optional[float] = None) -> np.ndarray:
    """Smoothness-priors detrend (Tarvainen 2002), as rPPG-Toolbox uses to remove
    slow drift before BPM estimation. Uses a sparse second-difference operator
    (scipy) for speed; falls back to a linear detrend if scipy is unavailable or
    the signal is too short."""
    lam = config.RPPG_DETREND_LAMBDA if lam is None else lam
    signal = np.asarray(signal, dtype=np.float64)
    n = signal.shape[0]
    if n < 3:
        return signal - np.mean(signal)
    try:
        from scipy.sparse import spdiags

        ident = np.identity(n)
        ones = np.ones(n)
        diags = np.array([ones, -2 * ones, ones])
        d2 = spdiags(diags, np.array([0, 1, 2]), n - 2, n).toarray()
        return (ident - np.linalg.inv(ident + (lam ** 2) * (d2.T @ d2))) @ signal
    except Exception:  # noqa: BLE001 - no scipy / singular -> linear detrend
        idx = np.arange(n)
        coeffs = np.polyfit(idx, signal, 1)
        return signal - np.polyval(coeffs, idx)


def bandpass(signal: np.ndarray, fps: float, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Zero-phase bandpass to the pulse band. scipy Butterworth (order 2) +
    filtfilt when available (the rPPG-Toolbox approach); otherwise a hard FFT
    bandpass so a minimal install still filters."""
    signal = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fps
    lo = max(1e-3, lo_hz / nyq)
    hi = min(0.999, hi_hz / nyq)
    if hi <= lo:
        return signal - np.mean(signal)
    try:
        from scipy import signal as sps

        b, a = sps.butter(2, [lo, hi], btype="bandpass")
        # filtfilt needs padlen < len(signal); guard very short clips.
        if signal.shape[0] > 3 * max(len(a), len(b)):
            return sps.filtfilt(b, a, signal)
    except Exception:  # noqa: BLE001 - no scipy / too short -> FFT bandpass
        log.debug("scipy bandpass unavailable/failed -- FFT fallback", exc_info=True)
    # FFT hard bandpass fallback.
    n = signal.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    spectrum = np.fft.rfft(signal - np.mean(signal))
    spectrum[(freqs < lo_hz) | (freqs > hi_hz)] = 0.0
    return np.fft.irfft(spectrum, n=n)


# ---------------------------------------------------------------------------
# BPM + spectral SNR
# ---------------------------------------------------------------------------


def bpm_and_snr(signal: np.ndarray, fps: float, lo_hz: float, hi_hz: float):
    """Read the BPM off the spectral peak inside the pulse band and compute the
    signal-to-noise ratio (dB) of that peak (+ its first harmonic) against the
    rest of the band -- rPPG-Toolbox's `_calculate_SNR` idea. Returns
    `(bpm, snr_db, freqs, power)`; `bpm` is None if the band is empty."""
    signal = np.asarray(signal, dtype=np.float64)
    n = signal.shape[0]
    if n < 4:
        return None, float("-inf"), np.array([]), np.array([])
    window = np.hanning(n)
    power = np.abs(np.fft.rfft((signal - np.mean(signal)) * window)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not band.any() or power[band].sum() <= 0:
        return None, float("-inf"), freqs, power
    band_freqs = freqs[band]
    band_power = power[band]
    peak_local = int(np.argmax(band_power))
    peak_freq = float(band_freqs[peak_local])
    # Parabolic interpolation of the spectral peak for a finer BPM than the raw
    # FFT bin resolution (fps/N) allows -- uses the peak's two neighbours.
    peak_global = int(np.flatnonzero(band)[peak_local])
    if 0 < peak_global < len(power) - 1:
        y0, y1, y2 = power[peak_global - 1], power[peak_global], power[peak_global + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if denom != 0:
            delta = 0.5 * (y0 - y2) / denom
            if -1.0 < delta < 1.0:
                df = freqs[1] - freqs[0]
                peak_freq = max(lo_hz, min(hi_hz, freqs[peak_global] + delta * df))
    bpm = peak_freq * 60.0

    # SNR: power within +/-0.2 Hz of the fundamental and first harmonic vs the
    # rest of the in-band power.
    interval = 0.2
    signal_mask = (np.abs(freqs - peak_freq) <= interval) | (
        np.abs(freqs - 2.0 * peak_freq) <= interval
    )
    signal_mask &= band
    sig_power = float(power[signal_mask].sum())
    noise_power = float(power[band & ~signal_mask].sum())
    if noise_power <= 0:
        snr_db = float("inf") if sig_power > 0 else float("-inf")
    else:
        snr_db = 10.0 * math.log10(max(sig_power, 1e-12) / noise_power)
    return bpm, snr_db, freqs, power


# ---------------------------------------------------------------------------
# Quality gate (the "unreliable instead of a bogus number" logic)
# ---------------------------------------------------------------------------


def _check(name: str, value: float, ok: bool, detail: str) -> Dict[str, object]:
    return {"name": name, "value": round(float(value), 4), "pass": bool(ok), "detail": detail}


def assess_quality(signal: ROISignal, snr_db: float) -> Dict[str, object]:
    """Run the signal-quality gates and return `{reliable, reason, checks}`. The
    thresholds live in config (env-overridable so Phase-8 field testing can tune
    them). The `reason` is a human sentence naming the specific cause(s) plus the
    mandatory "retry with steady lighting and stillness" guidance."""
    q = signal.quality_summary()
    checks: List[Dict[str, object]] = []
    causes: List[str] = []

    duration_ok = q["duration_s"] >= config.RPPG_MIN_DURATION_S
    checks.append(_check("duration", q["duration_s"], duration_ok,
                         f"clip length (need >= {config.RPPG_MIN_DURATION_S:.0f}s)"))
    if not duration_ok:
        causes.append(f"the clip was too short (need at least "
                      f"{config.RPPG_MIN_DURATION_S:.0f}s of steady footage)")

    fps_ok = q["fps"] >= config.RPPG_MIN_FPS
    checks.append(_check("fps", q["fps"], fps_ok,
                         f"frame rate (need >= {config.RPPG_MIN_FPS:.0f} fps)"))
    if not fps_ok:
        causes.append("the frame rate was too low")

    coverage_ok = q["coverage"] >= config.RPPG_MIN_FACE_COVERAGE
    checks.append(_check("face_coverage", q["coverage"], coverage_ok,
                         f"face visible fraction (need >= {config.RPPG_MIN_FACE_COVERAGE:.0%})"))
    if not coverage_ok:
        causes.append("a face was not clearly visible for enough of the clip")

    motion_ok = q["mean_motion"] <= config.RPPG_MAX_MOTION
    checks.append(_check("motion", q["mean_motion"], motion_ok,
                         f"movement (need <= {config.RPPG_MAX_MOTION})"))
    if not motion_ok:
        causes.append("there was too much movement (hold the camera and your head still)")

    bright = q["mean_brightness"]
    bright_ok = config.RPPG_MIN_BRIGHTNESS <= bright <= config.RPPG_MAX_BRIGHTNESS
    checks.append(_check("brightness", bright, bright_ok,
                         f"lighting ({config.RPPG_MIN_BRIGHTNESS:.0f}-{config.RPPG_MAX_BRIGHTNESS:.0f})"))
    if not bright_ok:
        if bright < config.RPPG_MIN_BRIGHTNESS:
            causes.append("the lighting was too dim")
        else:
            causes.append("the lighting was too bright")

    clip_ok = q["mean_clip_frac"] <= config.RPPG_MAX_CLIP_FRAC
    checks.append(_check("clipping", q["mean_clip_frac"], clip_ok,
                         f"over/under-exposed pixels (need <= {config.RPPG_MAX_CLIP_FRAC:.0%})"))
    if not clip_ok:
        causes.append("too much of the face was over- or under-exposed")

    snr_ok = snr_db >= config.RPPG_MIN_SNR_DB
    checks.append(_check("snr_db", snr_db, snr_ok,
                         f"pulse signal strength (need >= {config.RPPG_MIN_SNR_DB} dB)"))
    if not snr_ok:
        causes.append("no clear pulse signal was found")

    reliable = all(c["pass"] for c in checks)
    reason = None
    if not reliable:
        # De-duplicate while preserving order; keep the message readable.
        seen = set()
        unique = [c for c in causes if not (c in seen or seen.add(c))]
        cause_text = "; ".join(unique[:3]) if unique else "the signal quality was too low"
        reason = f"{cause_text[0].upper() + cause_text[1:]}. {config.RPPG_UNRELIABLE_MESSAGE}"
    return {"reliable": reliable, "reason": reason, "checks": checks, "summary": q}


# ---------------------------------------------------------------------------
# Waveform plot (matplotlib -> PNG; frontend stays dependency-free)
# ---------------------------------------------------------------------------


def render_waveform_png(result_waveform: np.ndarray, times: np.ndarray, *,
                        reliable: bool, bpm: Optional[float], reason: Optional[str]) -> bytes:
    """Render the filtered pulse waveform to a PNG (headless matplotlib "Agg").
    Green + a BPM title when reliable; muted + a clear "UNRELIABLE" banner + the
    reason when not. Always returns a valid PNG (a labelled empty plot if the
    waveform is degenerate)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w_in = config.RPPG_PLOT_WIDTH_PX / config.RPPG_PLOT_DPI
    h_in = config.RPPG_PLOT_HEIGHT_PX / config.RPPG_PLOT_DPI
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=config.RPPG_PLOT_DPI)
    try:
        # Show a readable window rather than the whole clip.
        if times.size and result_waveform.size:
            window = config.RPPG_PLOT_WINDOW_S
            mask = times <= (times[0] + window) if times[-1] - times[0] > window else np.ones_like(times, bool)
            t = times[mask]
            y = result_waveform[mask]
            if y.size and np.ptp(y) > 0:
                y = (y - np.mean(y)) / (np.std(y) or 1.0)
            color = "#1a9c5b" if reliable else "#9aa0a6"
            ax.plot(t, y, color=color, linewidth=1.6)
            ax.set_xlim(t[0], t[-1] if t[-1] > t[0] else t[0] + 1.0)
        else:
            ax.text(0.5, 0.5, "No waveform", ha="center", va="center", transform=ax.transAxes)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Pulse (a.u.)")
        ax.set_yticks([])
        ax.grid(True, alpha=0.2)
        if reliable and bpm is not None:
            ax.set_title(f"Estimated pulse waveform  —  {bpm:.0f} BPM", fontsize=13, color="#1a9c5b")
        else:
            ax.set_title("Estimated pulse waveform  —  UNRELIABLE", fontsize=13, color="#c0392b")
            if reason:
                fig.text(0.5, 0.01, reason, ha="center", va="bottom", fontsize=8,
                         color="#c0392b", wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1) if (not reliable and reason) else None)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        return buffer.getvalue()
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# The one operation
# ---------------------------------------------------------------------------


def estimate(signal: ROISignal) -> RPPGResult:
    """POS -> detrend -> bandpass -> BPM/SNR -> quality gate -> waveform PNG.
    Always returns an `RPPGResult`; when the quality gates fail it carries
    `reliable=False`, `bpm=None`, and an honest `reason` (never a bogus number).
    CPU-only, deterministic -- runs for real in the sandbox."""
    fps = signal.fps
    lo_hz = config.RPPG_MIN_BPM / 60.0
    hi_hz = config.RPPG_MAX_BPM / 60.0

    raw = pos_pulse(signal.rgb, fps)
    detrended = detrend(raw)
    waveform = bandpass(detrended, fps, lo_hz, hi_hz)
    times = np.arange(waveform.shape[0]) / fps if fps > 0 else np.arange(waveform.shape[0])

    bpm, snr_db, _freqs, _power = bpm_and_snr(waveform, fps, lo_hz, hi_hz)
    assessment = assess_quality(signal, snr_db if bpm is not None else float("-inf"))
    reliable = bool(assessment["reliable"]) and bpm is not None
    reason = assessment["reason"]
    if bpm is None and reason is None:
        reason = (f"No pulse could be recovered from the clip. "
                  f"{config.RPPG_UNRELIABLE_MESSAGE}")

    plot_png = render_waveform_png(
        waveform, times, reliable=reliable,
        bpm=bpm if reliable else None, reason=None if reliable else reason,
    )

    quality = {
        "checks": assessment["checks"],
        "summary": assessment["summary"],
        "band_bpm": [config.RPPG_MIN_BPM, config.RPPG_MAX_BPM],
        "fps_estimated": signal.fps_estimated,
    }
    result = RPPGResult(
        reliable=reliable,
        bpm=bpm if reliable else None,
        fps=fps,
        snr_db=snr_db if bpm is not None else float("-inf"),
        waveform=waveform,
        times=times,
        quality=quality,
        backend=signal.backend,
        reason=None if reliable else reason,
        plot_png=plot_png,
        meta=dict(signal.meta),
    )
    log.info("[rppg] estimate: reliable=%s bpm=%s snr=%.2fdB (motion=%.4f cov=%.2f "
             "bright=%.0f) backend=%s", reliable,
             None if not reliable else round(bpm, 1), result.snr_db,
             assessment["summary"]["mean_motion"], assessment["summary"]["coverage"],
             assessment["summary"]["mean_brightness"], signal.backend)
    return result
