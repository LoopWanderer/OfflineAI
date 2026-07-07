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


class AudioDataError(ValueError):
    """A string was not a valid base64 `data:audio/...` URL, or its base64
    payload could not be decoded. Callers turn this into a clean 422."""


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
