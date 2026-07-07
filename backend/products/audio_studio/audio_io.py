"""audio_io.py -- small, dependency-free audio byte helpers (Task 5.1).

Two things every Audio Studio tab needs, kept out of `service.py` so Tasks
5.2-5.5's own engine modules (`tts.py`, `stt.py`, `voice_convert.py`,
`music.py`) can reuse them without reaching into the router:

1. A base64 `data:audio/...` URL codec -- the same "everything travels as
   an in-memory data URL, no upload endpoint, no on-disk footprint"
   convention `backend/vlm.py` established for images
   (`image_bytes_to_data_url` / `data_url_to_image_bytes`), just
   audio-flavoured (vlm's regex is hardcoded to `image/...` mimes, so it
   cannot be reused directly here).
2. `write_tone_wav_bytes()` -- a valid short WAV (sine tone or silence) via
   the stdlib `wave` module only, no numpy/ffmpeg/pydub. Per
   `dev_phases/01_SANDBOX_WORKFLOW.md` section 2's mock-behavior table
   ("XTTS/TTS: writes a valid short WAV (tone or silence)... RVC/ACE-Step:
   same pattern"), this is the ONE placeholder-audio generator every
   Task-5.1 stub endpoint shares; Tasks 5.2-5.5 may keep calling it from
   their own engine module's mock branch, or grow their own.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` section 3): every line
here is pure Python (base64, wave, struct, math -- all stdlib) and runs FOR
REAL in the sandbox; there is no engine/model touchpoint in this module.
"""

from __future__ import annotations

import base64
import io
import math
import re
import struct
import wave
from typing import Tuple

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>audio/[^;]+(?:;[^;]+)*?);base64,(?P<b64>.*)$", re.S
)

# Transcribe (Task 5.3) is the one Audio Studio endpoint that also accepts a
# VIDEO upload (its audio track is transcribed -- faster-whisper decodes any
# container directly, no separate extraction step needed); every other tab
# stays audio-only via `data_url_to_audio_bytes` above.
_MEDIA_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>(?:audio|video)/[^;]+(?:;[^;]+)*?);base64,(?P<b64>.*)$", re.S
)


class AudioDataError(ValueError):
    """A string was not a valid base64 `data:audio/...` (or, where accepted,
    `data:video/...`) URL, or its base64 payload could not be decoded.
    Callers turn this into a clean 422."""


def audio_bytes_to_data_url(data: bytes, mime: str) -> str:
    """Encode raw audio bytes as a base64 `data:` URL -- the form every
    Audio Studio request/response carries audio in (never a separate
    upload/file-serving route)."""
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def data_url_to_audio_bytes(url: str) -> Tuple[bytes, str]:
    """Decode a base64 audio `data:` URL back to `(bytes, mime)`."""
    match = _DATA_URL_RE.match(url or "")
    if match is None:
        raise AudioDataError(
            "expected a base64 'data:audio/<type>;base64,...' URL -- this "
            "app runs offline, so audio must be embedded inline (remote "
            "http(s) URLs and bare file paths cannot be fetched)"
        )
    try:
        return base64.b64decode(match.group("b64")), match.group("mime")
    except ValueError as exc:  # binascii.Error is a ValueError subclass
        raise AudioDataError(f"audio data: URL holds invalid base64: {exc}") from exc


def data_url_to_media_bytes(url: str) -> Tuple[bytes, str]:
    """Decode a base64 `data:audio/...` OR `data:video/...` URL back to
    `(bytes, mime)` -- Transcribe's video-upload allowance (§5.2 "video --
    extract audio track"). faster-whisper decodes the audio track straight
    out of any video container via its bundled PyAV, so no separate
    extraction step happens here; this just widens what counts as a valid
    upload."""
    match = _MEDIA_DATA_URL_RE.match(url or "")
    if match is None:
        raise AudioDataError(
            "expected a base64 'data:audio/<type>;base64,...' or "
            "'data:video/<type>;base64,...' URL -- this app runs offline, so "
            "media must be embedded inline (remote http(s) URLs and bare "
            "file paths cannot be fetched)"
        )
    try:
        return base64.b64decode(match.group("b64")), match.group("mime")
    except ValueError as exc:  # binascii.Error is a ValueError subclass
        raise AudioDataError(f"media data: URL holds invalid base64: {exc}") from exc


def write_tone_wav_bytes(
    duration_s: float,
    *,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
    amplitude: float = 0.2,
    silent: bool = False,
) -> bytes:
    """A valid mono 16-bit PCM WAV file, entirely in memory: a short sine
    tone, or silence if `silent`. No numpy/ffmpeg -- `wave` + `struct` are
    stdlib, so this needs nothing beyond a base Python install and produces
    the same bytes on every platform (Linux sandbox or Windows production).
    """
    n_samples = max(1, int(round(max(0.0, duration_s) * sample_rate)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        if silent:
            wav_file.writeframes(b"\x00\x00" * n_samples)
        else:
            frames = bytearray()
            for i in range(n_samples):
                t = i / sample_rate
                value = int(amplitude * 32767 * math.sin(2 * math.pi * freq_hz * t))
                frames += struct.pack("<h", value)
            wav_file.writeframes(bytes(frames))
    return buffer.getvalue()


def probe_wav_duration_s(data: bytes) -> float:
    """Best-effort duration (seconds) of a WAV file's bytes; 0.0 if `data`
    cannot be parsed as WAV (e.g. a browser-recorded webm/ogg clip -- real
    decoding of those needs ffprobe, out of scope for the Task-5.1 stub;
    Task 5.2+ engines probe real uploads through their own real-mode path).
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate() or 1
            return frames / float(rate)
    except (wave.Error, EOFError, ValueError):
        return 0.0


def _read_wav_mono_pcm16(data: bytes) -> Tuple[bytes, int]:
    """Return `(frames, sample_rate)` as mono 16-bit PCM for a WAV blob.

    Stereo/multi-channel input is down-mixed by averaging channels; a
    non-16-bit or unparseable blob raises `AudioDataError`. Pure stdlib
    (`wave` + `struct`) so it runs identically on the sandbox and Windows.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            n_channels = wav_file.getnchannels()
            sampwidth = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError, ValueError) as exc:
        raise AudioDataError(f"not a readable PCM WAV: {exc}") from exc
    if sampwidth != 2:
        raise AudioDataError(
            f"expected 16-bit PCM WAV for concatenation, got {sampwidth * 8}-bit"
        )
    if n_channels <= 1:
        return frames, rate
    # Down-mix N channels -> mono by averaging each frame's channels.
    total = len(frames) // 2
    samples = struct.unpack("<%dh" % total, frames)
    mono = [
        int(sum(samples[i : i + n_channels]) / n_channels)
        for i in range(0, total - (total % n_channels), n_channels)
    ]
    return struct.pack("<%dh" % len(mono), *mono), rate


def concat_wav_bytes(
    chunks: "list[bytes]", *, gap_s: float = 0.0, sample_rate: int = 16000
) -> bytes:
    """Concatenate mono PCM16 WAV blobs into ONE WAV, inserting `gap_s` of
    silence between consecutive chunks.

    This is the "concatenate so multi-page narration works" half of Task
    5.2's chunk-then-join TTS pipeline: `tts.py` renders each sentence-chunk
    to a WAV blob and this stitches them into the single clip the tab plays.
    All chunks must share a sample rate (the engine produces uniform-rate
    chunks; a mismatch raises rather than silently resampling). `sample_rate`
    only sizes the (empty, silent) result when `chunks` is empty. Pure stdlib
    -- no numpy/ffmpeg -- so it is deterministic across platforms.
    """
    frames_out = bytearray()
    rate: int | None = None
    gap_bytes = b""
    present = [c for c in chunks if c]
    for i, chunk in enumerate(present):
        frames, chunk_rate = _read_wav_mono_pcm16(chunk)
        if rate is None:
            rate = chunk_rate
            gap_samples = max(0, int(round(max(0.0, gap_s) * rate)))
            gap_bytes = b"\x00\x00" * gap_samples
        elif chunk_rate != rate:
            raise AudioDataError(
                f"cannot concatenate WAV chunks at different sample rates "
                f"({rate} vs {chunk_rate}) -- resampling is out of scope"
            )
        if i > 0 and gap_bytes:
            frames_out += gap_bytes
        frames_out += frames
    out_rate = rate if rate is not None else int(sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(out_rate)
        wav_file.writeframes(bytes(frames_out))
    return buffer.getvalue()
