"""talking_photo.py -- the OPTIONAL MuseTalk talking-photo keepsake (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 (5) + `dev_phases/PHASE_6_ATELIER.md` Task 6.5:
"Talking photo -- OPTIONAL pack: MuseTalk lip-sync (~6-8GB) animating a portrait
to a TTS/recorded voice line, capability-gated on weights presence and
load-swapped exclusively". This is the ONE permitted NEW integration in the
Wedding sub-module -- everything else orchestrates an engine that already exists.
It still stays inside the established interface: MuseTalk reuses the `lip_sync`
`MODEL_TABLE` row (engine `inprocess`, §7.3), registers its loader/unloader with
the Model Manager (`register_inprocess`, like XTTS/whisper/ACE-Step), and is
gated + load-swapped exactly like the optional Higgs / Wan packs.

The keepsake is a two-engine orchestration:

  1. **Voice line** -- either the couple's own recording, or a line spoken by the
     SHARED XTTS engine (`tts.synthesize()`, Task 5.2) under Wedding's scope.
  2. **Lip-sync** -- MuseTalk animates the portrait to that audio. Because
     MuseTalk (~6-8GB) and XTTS cannot both stay resident within budget, the
     voice is synthesized FIRST, then `acquire()` swaps XTTS out before loading
     MuseTalk ("load-swapped exclusively", §7.1). The unload/load lines the Model
     Manager logs are the "clean engine hand-offs" evidence.

**Capability gate** (`talking_photo_capability()`): the keepsake is offered only
when the pack is available -- mock mode -> available (a representative animation
renders in the sandbox so the whole flow + the XTTS->MuseTalk swap are
demonstrable); real mode -> available only if enabled AND the MuseTalk weights
are present. Missing -> cleanly gated with the honest note; the rest of Wedding
works without it (§7.2 "capability-gated on weights presence").

**Mock / real split** (`dev_phases/01_SANDBOX_WORKFLOW.md` §2):
  * ``RealMuseTalk`` (written now, executed only in Phase 8): drives the MuseTalk
    inference (import-lazy so the sandbox never needs torch/musetalk; a missing
    package/weights raises a clear `MuseTalkModelMissingError`). Blind-authored
    from the project's documented interface, reconciled in Phase 8 (DV-233/234).
  * ``MockMuseTalk`` (sandbox default): NO torch, NO weights. Produces a
    genuinely-viewable animation of the ACTUAL portrait -- a gentle mouth-region
    "talking" motion whose length matches the voice line -- as an animated WebP
    (GIF fallback), NOT a labelled placeholder, plus a sidecar recording the
    inputs. So the clip player + the swap are demonstrable in the sandbox; only
    real lip-sync FIDELITY (and the mp4 output) are Phase-8 ledger rows.

Both implementations honour the SAME `LipSyncEngine` contract, frozen here so
Phase 8 is a config flip plus debugging, not a rewrite. All Python is
OS-agnostic.
"""

from __future__ import annotations

import io
import logging
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from backend import config, model_manager
from backend.products.audio_studio import audio_io

log = logging.getLogger("offline_ai.atelier.wedding.talking_photo")

PRODUCT_ID = config.WEDDING_PRODUCT_ID
LIPSYNC_KEY = config.WEDDING_LIPSYNC_KEY

ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TalkingPhotoError(RuntimeError):
    """Base class for everything this module raises."""


class MuseTalkModelMissingError(TalkingPhotoError):
    """The real MuseTalk package/weights are not installed/available. Only the
    REAL path raises this (Phase 8); the sandbox mock never needs them."""


class TalkingPhotoUnavailableError(TalkingPhotoError):
    """The keepsake was requested but the pack is not available (the capability
    gate) -- the service maps it to a clean 409."""


# ---------------------------------------------------------------------------
# The animate result
# ---------------------------------------------------------------------------


@dataclass
class TalkingPhotoResult:
    """One rendered talking photo: the clip file + the facts the UI/tests read."""

    clip_bytes: bytes
    mime: str
    filename: str
    seconds: float
    fps: int
    frames: int
    backend: str          # "mock" | "real"
    voice_source: str     # "tts" | "recording"
    meta: Dict[str, Any] = field(default_factory=dict)

    def data_url(self) -> str:
        import base64

        return f"data:{self.mime};base64," + base64.b64encode(self.clip_bytes).decode("ascii")


# ===========================================================================
# The engine contract (mock + real share it)
# ===========================================================================


class LipSyncEngine(ABC):
    """The frozen interface the Model Manager drives and this module calls.

    `load`/`unload` are the Model-Manager loader/unloader hooks; `animate` is the
    one operation. Thread-safety mirrors the TTS synthesizer: one animation runs
    at a time under the Model Manager's product lock, but `load()`/`unload()` can
    be called from Release VRAM on another thread, so the loaded flag is
    guarded."""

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
    def _render_clip(
        self, portrait_path: Path, audio_path: Path, *, seconds: float, fps: int, out_path: Path,
    ) -> TalkingPhotoResult:
        """Render the lip-synced clip for `portrait_path` + `audio_path` to
        `out_path`, returning a `TalkingPhotoResult`."""

    # -- the one operation ----------------------------------------------------

    def animate(
        self,
        portrait_path: Path,
        audio_path: Path,
        *,
        seconds: Optional[float] = None,
        fps: Optional[int] = None,
        out_path: Path,
        on_progress: Optional[ProgressCb] = None,
    ) -> TalkingPhotoResult:
        """Animate `portrait_path` to `audio_path`. The Model Manager acquire()
        already loaded us; `load()` is a defensive no-op so a direct call still
        works. The clip length follows the voice line's duration (capped)."""
        progress = on_progress or _noop_progress
        self.load()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        duration = seconds if seconds is not None else probe_audio_seconds(audio_path)
        duration = max(0.5, min(config.WEDDING_TALKING_PHOTO_MAX_SECONDS, float(duration)))
        the_fps = int(fps if fps is not None else config.WEDDING_TALKING_PHOTO_FPS)

        progress(0.15, "Animating the portrait…")
        result = self._render_clip(
            portrait_path, audio_path, seconds=duration, fps=the_fps, out_path=out_path
        )
        progress(1.0, "Keepsake ready")
        log.info(
            "[%s musetalk] animated %s to %s -> %s (%.2fs @ %dfps, %d frames)",
            self.backend, Path(portrait_path).name, Path(audio_path).name,
            result.filename, result.seconds, result.fps, result.frames,
        )
        return result


# ===========================================================================
# Mock engine (sandbox / component_mode("lip_sync") == "mock")
# ===========================================================================


class MockMuseTalk(LipSyncEngine):
    """Sandbox stand-in for MuseTalk. No torch, no weights, no GPU. Produces a
    genuinely-viewable "talking" animation of the ACTUAL portrait: the lower-face
    (mouth) band is gently stretched/squashed frame to frame so the portrait
    appears to speak for the length of the voice line -- NOT a placeholder. Real
    MuseTalk lip-sync fidelity + mp4 output are Phase-8 ledger rows."""

    backend = "mock"

    def _do_load(self) -> None:
        spec = config.MODEL_TABLE[LIPSYNC_KEY]
        log.info(
            "[mock musetalk] 'loaded' %s (no real weights in mock mode; est ~%.1fGB "
            "reserved on the meter)", spec.model_id, spec.vram_gb,
        )

    def _do_unload(self) -> None:
        log.info("[mock musetalk] 'unloaded'")

    def _render_clip(
        self, portrait_path: Path, audio_path: Path, *, seconds: float, fps: int, out_path: Path,
    ) -> TalkingPhotoResult:
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(portrait_path) as opened:
                still = opened.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise TalkingPhotoError(f"could not read the portrait ({exc})") from exc

        # Downscale so a long clip of a big portrait stays a manageable in-memory
        # placeholder.
        edge = 384
        scale = min(1.0, edge / float(max(still.size) or 1))
        if scale < 1.0:
            still = still.resize(
                (max(16, int(still.width * scale)), max(16, int(still.height * scale))),
                Image.LANCZOS,
            )
        width, height = still.size

        # The mouth band: roughly the lower third of the face (upper-centre of the
        # portrait), animated with a gentle open/close driven by a few overlaid
        # sine components so the motion reads as speech, not a metronome.
        band_top = int(height * 0.60)
        band_bottom = int(height * 0.80)
        band_h = max(2, band_bottom - band_top)

        n = max(2, int(round(seconds * fps)))
        frame_imgs = []
        for i in range(n):
            t = i / fps
            # 0..1 "mouth openness" from layered sines (a natural-looking mumble).
            openness = 0.5 + 0.5 * (
                0.6 * math.sin(2 * math.pi * 3.1 * t)
                + 0.3 * math.sin(2 * math.pi * 5.7 * t + 1.0)
                + 0.1 * math.sin(2 * math.pi * 9.3 * t + 2.0)
            )
            openness = max(0.0, min(1.0, openness))
            frame = still.copy()
            band = still.crop((0, band_top, width, band_bottom))
            # Stretch the mouth band vertically by up to ~14% and re-seat it, so
            # the lips/jaw appear to open and close.
            stretch = 1.0 + 0.14 * openness
            new_h = max(2, int(band_h * stretch))
            stretched = band.resize((width, new_h), Image.LANCZOS)
            paste_top = band_bottom - new_h  # grow downward from the chin
            frame.paste(stretched, (0, paste_top))
            frame_imgs.append(frame)

        duration_ms = max(1, int(round(1000.0 / fps)))
        filename = "wedding_talking_photo.webp"
        buffer = io.BytesIO()
        try:
            frame_imgs[0].save(
                buffer, format="WEBP", save_all=True, append_images=frame_imgs[1:],
                duration=duration_ms, loop=0, method=4, quality=80,
            )
            mime = "image/webp"
        except Exception:  # noqa: BLE001 - some Pillow builds lack animated WebP; GIF fallback
            log.info("[mock musetalk] animated WebP unavailable -- GIF fallback")
            buffer = io.BytesIO()
            frame_imgs[0].save(
                buffer, format="GIF", save_all=True, append_images=frame_imgs[1:],
                duration=duration_ms, loop=0, disposal=2,
            )
            filename = "wedding_talking_photo.gif"
            mime = "image/gif"
        data = buffer.getvalue()
        out_path = out_path.with_name(filename)
        out_path.write_bytes(data)
        _write_sidecar(out_path, {
            "backend": "mock", "portrait": Path(portrait_path).name,
            "audio": Path(audio_path).name, "seconds": round(seconds, 3), "fps": fps,
            "frames": n,
            "note": ("mock MuseTalk -- a representative mouth-motion animation of the "
                     "portrait; real lip-sync fidelity + mp4 output are Phase-8 ledger "
                     "rows (docs/DEFERRED_VERIFICATION.md)"),
        })
        return TalkingPhotoResult(
            clip_bytes=data, mime=mime, filename=filename, seconds=seconds, fps=fps,
            frames=n, backend="mock", voice_source="",
            meta={"representative": True},
        )


# ===========================================================================
# Real engine (written now, executed in Phase 8)
# ===========================================================================


class RealMuseTalk(LipSyncEngine):  # pragma: no cover - real path, Phase 8
    """The real MuseTalk path (TMElyralab/MuseTalk). Import-lazy so the sandbox
    never needs torch/musetalk; blind-authored from the project's documented
    inference interface and reconciled in Phase 8 (docs/DEFERRED_VERIFICATION.md
    DV-233/DV-234). A missing package/weights raises a clear
    `MuseTalkModelMissingError`."""

    backend = "real"

    def __init__(self) -> None:
        super().__init__()
        self._pipeline = None

    def _do_load(self) -> None:
        try:
            import torch  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise MuseTalkModelMissingError(
                "MuseTalk is not installed. Install the MuseTalk package + a torch "
                "CUDA build and fetch the weights (scripts/download_all.py, optional "
                "pack) before enabling the talking-photo keepsake. Underlying error: "
                f"{exc}"
            ) from exc
        if not musetalk_weights_present():
            raise MuseTalkModelMissingError(
                f"MuseTalk weights are missing under '{config.WEDDING_MUSETALK_WEIGHTS_DIR}' "
                f"-- fetch the optional pack first."
            )
        # The exact MuseTalk load/inference call is reconciled in Phase 8; the
        # contract (load here, animate in _render_clip, unload below) is frozen.
        log.info("MuseTalk loaded (%s)", config.WEDDING_MUSETALK_MODEL_ID)

    def _do_unload(self) -> None:
        self._pipeline = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            log.debug("torch cache clear on MuseTalk unload skipped", exc_info=True)
        log.info("MuseTalk unloaded")

    def _render_clip(
        self, portrait_path: Path, audio_path: Path, *, seconds: float, fps: int, out_path: Path,
    ) -> TalkingPhotoResult:
        # Phase-8 reconciliation: drive MuseTalk inference (portrait + audio -> a
        # lip-synced mp4). The node/CLI wiring is blind-authored and verified on
        # hardware (DV-233). Kept behind `# pragma: no cover`.
        raise MuseTalkModelMissingError(
            "the real MuseTalk render path is reconciled in Phase 8 "
            "(docs/DEFERRED_VERIFICATION.md DV-233); it is never exercised in the "
            "sandbox"
        )


# ===========================================================================
# Engine registry + Model-Manager integration
# ===========================================================================

_engine: Optional[LipSyncEngine] = None
_guard = threading.Lock()


def build_engine() -> LipSyncEngine:
    """Construct the mock or real engine per `component_mode('lip_sync')`.
    (Public so a Phase-8 check / a test can build one directly.)"""
    return RealMuseTalk() if config.component_mode("lip_sync") == "real" else MockMuseTalk()


def get_engine() -> LipSyncEngine:
    """The app-wide MuseTalk engine (created lazily, thread-safe)."""
    global _engine
    with _guard:
        if _engine is None:
            _engine = build_engine()
        return _engine


def reset_engine() -> None:
    """Drop the cached engine (tests use this to flip modes cleanly)."""
    global _engine
    with _guard:
        if _engine is not None:
            try:
                _engine.unload()
            except Exception:  # noqa: BLE001
                log.debug("reset_engine: unload failed (ignored)", exc_info=True)
        _engine = None


def register_with_manager(manager) -> None:
    """Register MuseTalk's in-process loader/unloader pair with the Model Manager
    (mirrors `tts.register_with_manager`). Idempotent."""
    manager.register_inprocess(
        LIPSYNC_KEY,
        loader=lambda spec: get_engine().load(),
        unloader=lambda spec: get_engine().unload(),
    )


# ===========================================================================
# Capability gate (mirrors tts.higgs_available / storyforge video_capability)
# ===========================================================================


def musetalk_weights_present() -> bool:
    """True iff the MuseTalk weights are installed under the HF hub cache (the
    real-mode half of the capability gate; mirrors `tts._higgs_weights_present`)."""
    root = config.WEDDING_MUSETALK_WEIGHTS_DIR
    if not root.exists():
        return False
    repo_dir = "models--" + config.WEDDING_MUSETALK_MODEL_ID.replace("/", "--")
    return (root / repo_dir).exists()


def musetalk_available() -> bool:
    """True iff the talking-photo keepsake may be used: the pack is enabled AND
    (in real mode) its weights are present. In mock mode the mock engine is
    always "present" when enabled, so the XTTS->MuseTalk swap is demonstrable in
    the sandbox without the ~6-8GB download."""
    if not config.WEDDING_TALKING_PHOTO_ENABLED:
        return False
    if config.component_mode("lip_sync") == "mock":
        return True
    return musetalk_weights_present()


def talking_photo_capability() -> Dict[str, Any]:
    """Whether the keepsake should be OFFERED, and why -- the gate that lets the
    feature degrade gracefully when the optional pack is absent (identical shape
    to storyforge's `video_capability`)."""
    mode = config.component_mode("lip_sync")
    if not config.WEDDING_TALKING_PHOTO_ENABLED:
        return {"available": False, "installed": musetalk_weights_present(), "mode": mode,
                "reason": "The talking-photo keepsake is disabled by configuration."}
    if mode == "mock":
        return {"available": True, "installed": False, "mode": "mock",
                "reason": config.WEDDING_TALKING_PHOTO_MOCK_NOTE}
    if not musetalk_weights_present():
        return {"available": False, "installed": False, "mode": "real",
                "reason": config.WEDDING_TALKING_PHOTO_NOTE}
    return {"available": True, "installed": True, "mode": "real",
            "reason": "MuseTalk ready."}


def clip_vram_gb() -> float:
    """Estimated peak VRAM while the clip renders -- the shared `lip_sync` row."""
    spec = config.MODEL_TABLE.get(LIPSYNC_KEY)
    return float(getattr(spec, "vram_gb", 7.0)) if spec else 7.0


# ===========================================================================
# Engine acquisition (exclusive load-swap: unload any sibling, then MuseTalk)
# ===========================================================================


def acquire(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Swap the Model Manager to MuseTalk under Wedding's product-scope, unloading
    any resident SIBLING (a Flux base, an edit tool, ACE-Step, or -- crucially --
    the XTTS engine that just spoke the voice line) first, so MuseTalk (~6-8GB) is
    the ONLY Wedding engine resident ("load-swapped exclusively", §7.1). Registers
    MuseTalk's loader/unloader (idempotent). Returns the post-acquire status."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    register_with_manager(manager)
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded & (set(config.WEDDING_ENGINE_KEYS) - {LIPSYNC_KEY})
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Wedding: swapping to MuseTalk -- unloading %s before loading '%s' "
            "(load-swapped exclusively, §7.1)",
            sorted(resident_others), LIPSYNC_KEY,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [LIPSYNC_KEY])


def release_engine(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload MuseTalk (the "then RELEASE" step after the keepsake renders)."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# Audio helpers
# ===========================================================================


def probe_audio_seconds(audio_path: Path) -> float:
    """The voice line's duration in seconds. Reads a WAV header for real (stdlib
    `wave` via `audio_io`); a non-WAV clip that can't be probed falls back to a
    sensible default so the mock clip still has a length."""
    try:
        data = Path(audio_path).read_bytes()
    except OSError:
        return 6.0
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            return max(0.5, audio_io.probe_wav_duration_s(data))
        except Exception:  # noqa: BLE001 - a malformed WAV -> default
            return 6.0
    # A compressed recording (webm/opus/...) needs ffmpeg to probe precisely
    # (Phase 8); the mock uses a default length so the clip still renders.
    return 6.0


# ===========================================================================
# The whole keepsake (voice line -> MuseTalk), the service's entry point
# ===========================================================================


def create_talking_photo(
    portrait_path: Path,
    audio_path: Path,
    *,
    voice_source: str,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    acquire_engine: bool = True,
    release: bool = True,
) -> TalkingPhotoResult:
    """Animate `portrait_path` to the already-prepared `audio_path` via MuseTalk.
    The caller has already synthesized/decoded the voice line (and, for the TTS
    path, released XTTS); this acquires MuseTalk (swapping out any sibling), runs
    the animation, and releases. Raises `TalkingPhotoUnavailableError` when the
    pack is not available (the capability gate)."""
    cap = talking_photo_capability()
    if not cap.get("available"):
        raise TalkingPhotoUnavailableError(str(cap.get("reason", config.WEDDING_TALKING_PHOTO_NOTE)))

    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress

    if acquire_engine:
        acquire(manager=manager)
    log.info(
        "Wedding: rendering talking-photo keepsake via MuseTalk (voice=%s, est "
        "VRAM %.2fGB)", voice_source, manager.estimated_vram_gb(),
    )
    try:
        result = get_engine().animate(
            portrait_path, audio_path, out_path=save_dir / "wedding_talking_photo.webp",
            on_progress=progress,
        )
    finally:
        if release:
            released = release_engine(manager=manager)
            log.info("Wedding: released MuseTalk after the keepsake (unloaded=%s)", released)
    result.voice_source = voice_source
    result.meta["est_vram_gb"] = manager.estimated_vram_gb()
    return result


def _write_sidecar(out_path: Path, payload: Dict[str, Any]) -> None:
    import json

    try:
        out_path.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:  # pragma: no cover - sidecar is best-effort
        log.debug("talking-photo sidecar write skipped for %s", out_path, exc_info=True)
