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

3. A small pure-stdlib PCM16 DSP kit (Task 5.5, Make Music): tone/read/
   resample/normalize/gain/mix/splice on mono 16-bit frames, and the
   top-level `mix_wav_over_bed()` behind "your singing + generated backing"
   (§5.3 -- generate an instrumental, then loudness-normalize + mix a user
   vocal over it at a chosen offset). This is REAL DSP, not a mock: it runs
   for real in the sandbox on WAV input (`01_SANDBOX_WORKFLOW.md` section 3
   lists "pydub/ffmpeg assembly" as sandbox-real; this repo does the assembly
   with the stdlib `wave` module so it needs neither, and behaves identically
   on Linux and Windows). The mock ACE-Step engine (`music.py`) also uses the
   frame-level helpers to genuinely splice a fresh tone into just the
   repaint range / append audio for extend, so the iterative ops are
   observable in the sandbox. Decoding a COMPRESSED recorded vocal (webm/opus)
   to WAV before mixing needs ffmpeg -- that ONE touchpoint lives in
   `music.py` (import-lazy) and is a Phase-8 ledger row; the mix maths here
   stay stdlib.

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


# ===========================================================================
# PCM16 DSP kit (Task 5.5, Make Music) -- pure stdlib, runs REAL in the sandbox
# ===========================================================================
# The frame-level primitives Make Music is built on: raw mono 16-bit PCM in,
# raw mono 16-bit PCM out (no WAV header), so `music.py`'s mock can splice a
# fresh tone into just the repaint range / append audio for extend, and the
# vocal mix can decode -> resample -> normalize -> sum without numpy/ffmpeg.
# "Mono PCM16" here always means little-endian signed 16-bit samples, one
# channel, matching what `write_tone_wav_bytes` and `_read_wav_mono_pcm16`
# produce/consume.

_PCM16_MIN = -32768
_PCM16_MAX = 32767


def read_wav_mono_pcm16(data: bytes) -> Tuple[bytes, int]:
    """Public wrapper of `_read_wav_mono_pcm16`: a WAV blob -> `(mono PCM16
    frames, sample_rate)`. Stereo is down-mixed by averaging; a non-16-bit or
    unparseable blob raises `AudioDataError`."""
    return _read_wav_mono_pcm16(data)


def pcm16_to_wav_bytes(frames: bytes, sample_rate: int) -> bytes:
    """Wrap raw mono PCM16 frames in a WAV container -- the inverse of
    `read_wav_mono_pcm16`."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(frames)
    return buffer.getvalue()


def tone_pcm16(
    duration_s: float, *, freq_hz: float = 220.0, sample_rate: int = 22050, amplitude: float = 0.2
) -> bytes:
    """Raw mono PCM16 frames of a sine tone (NO WAV header), built by tiling
    one precomputed period so even a long tone is cheap + deterministic. The
    frame-level counterpart to the WAV-returning placeholder tones tts.py /
    voice_convert.py build; `music.py`'s mock splices these into a prior clip
    for the repaint/extend ops. Returns `b""` for a zero/negative duration."""
    n_samples = max(0, int(round(max(0.0, duration_s) * sample_rate)))
    if n_samples == 0:
        return b""
    period = max(1, int(round(sample_rate / max(1.0, freq_hz))))
    amp = int(max(0.0, min(1.0, amplitude)) * _PCM16_MAX)
    one_period = bytearray()
    for i in range(period):
        one_period += struct.pack("<h", int(amp * math.sin(2 * math.pi * i / period)))
    reps = n_samples // period + 1
    return (bytes(one_period) * reps)[: n_samples * 2]


def resample_pcm16_mono(frames: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of mono PCM16 frames from `src_rate` to
    `dst_rate`. Pure stdlib (struct + float math) -- good enough to rate-match
    the two mix stems (on the GPU box real ACE-Step + a real recording already
    share a rate, so this is a no-op there; in the sandbox it lets a 22.05kHz
    mock bed accept an 8kHz test vocal). No-op when the rates already match."""
    if src_rate == dst_rate or not frames:
        return frames
    n_in = len(frames) // 2
    if n_in == 0:
        return b""
    samples = struct.unpack("<%dh" % n_in, frames)
    n_out = max(1, int(round(n_in * dst_rate / float(src_rate))))
    if n_out == 1:
        return struct.pack("<h", samples[0])
    ratio = (n_in - 1) / float(n_out - 1)
    out = []
    for i in range(n_out):
        pos = i * ratio
        left = int(pos)
        frac = pos - left
        if left + 1 < n_in:
            value = samples[left] * (1.0 - frac) + samples[left + 1] * frac
        else:
            value = samples[left]
        out.append(_clamp16(int(round(value))))
    return struct.pack("<%dh" % len(out), *out)


def pcm16_rms_dbfs(frames: bytes) -> float:
    """RMS level of mono PCM16 frames in dBFS (0 dBFS == full scale). Returns a
    floor sentinel (-120.0) for silence/empty so callers can treat it as
    'effectively silent' without an -inf."""
    n = len(frames) // 2
    if n == 0:
        return -120.0
    samples = struct.unpack("<%dh" % n, frames)
    mean_sq = sum(s * s for s in samples) / float(n)
    if mean_sq <= 0.0:
        return -120.0
    return 20.0 * math.log10(math.sqrt(mean_sq) / float(_PCM16_MAX))


def pcm16_apply_gain(frames: bytes, gain_db: float) -> bytes:
    """Apply a dB gain to mono PCM16 frames, hard-clipping at +/-full scale.
    A gain of 0 (or empty input) is a no-op."""
    if not frames or gain_db == 0.0:
        return frames
    factor = 10.0 ** (gain_db / 20.0)
    n = len(frames) // 2
    samples = struct.unpack("<%dh" % n, frames)
    out = [_clamp16(int(round(s * factor))) for s in samples]
    return struct.pack("<%dh" % n, *out)


def pcm16_normalize(
    frames: bytes, target_dbfs: float, *, max_boost_db: float = 20.0
) -> Tuple[bytes, float]:
    """Gain mono PCM16 frames toward `target_dbfs` RMS, capping how much a
    quiet stem is boosted (so a near-silent vocal isn't amplified into pure
    noise chasing the target). Returns `(frames, applied_gain_db)`; a silent
    stem is returned untouched."""
    current = pcm16_rms_dbfs(frames)
    if current <= -119.0:
        return frames, 0.0
    gain = min(target_dbfs - current, max_boost_db)
    return pcm16_apply_gain(frames, gain), gain


def pcm16_mix(
    bed: bytes,
    vocal: bytes,
    *,
    offset_samples: int = 0,
    bed_gain_db: float = 0.0,
    vocal_gain_db: float = 0.0,
) -> bytes:
    """Sum two mono PCM16 streams into one, placing `vocal` starting at
    `offset_samples` into `bed`, hard-clipping the sum. The output runs as long
    as whichever stem reaches furthest (a late/long vocal lengthens the track).
    Optional per-stem dB trims are applied first (the mixer ducks the bed and
    trims the vocal through these)."""
    if bed_gain_db:
        bed = pcm16_apply_gain(bed, bed_gain_db)
    if vocal_gain_db:
        vocal = pcm16_apply_gain(vocal, vocal_gain_db)
    bed_n = len(bed) // 2
    voc_n = len(vocal) // 2
    offset = max(0, int(offset_samples))
    total = max(bed_n, offset + voc_n)
    if total == 0:
        return b""
    bed_s = struct.unpack("<%dh" % bed_n, bed) if bed_n else ()
    voc_s = struct.unpack("<%dh" % voc_n, vocal) if voc_n else ()
    out = bytearray(total * 2)
    for i in range(total):
        acc = bed_s[i] if i < bed_n else 0
        vi = i - offset
        if 0 <= vi < voc_n:
            acc += voc_s[vi]
        struct.pack_into("<h", out, i * 2, _clamp16(acc))
    return bytes(out)


def splice_pcm16(
    frames: bytes, sample_rate: int, *, start_s: float, end_s: float, insert: bytes
) -> bytes:
    """Replace the `[start_s, end_s)` region of mono PCM16 `frames` with
    `insert` (mono PCM16 at the same rate), keeping the audio before and after
    intact -- the primitive behind REPAINT (mock: a fresh tone for just that
    range; real ACE-Step regenerates it). `insert` is truncated/zero-padded to
    the region length so the total duration is preserved."""
    n = len(frames) // 2
    start = max(0, min(n, int(round(max(0.0, start_s) * sample_rate))))
    end = max(start, min(n, int(round(max(0.0, end_s) * sample_rate))))
    region_bytes = (end - start) * 2
    ins = insert[:region_bytes]
    if len(ins) < region_bytes:
        ins = ins + b"\x00\x00" * ((region_bytes - len(ins)) // 2)
    return frames[: start * 2] + ins + frames[end * 2:]


def mix_wav_over_bed(
    bed_wav_bytes: bytes,
    vocal_wav_bytes: bytes,
    *,
    offset_s: float = 0.0,
    target_dbfs: float = -18.0,
    vocal_gain_db: float = 0.0,
    bed_duck_db: float = -3.0,
    max_boost_db: float = 20.0,
) -> Tuple[bytes, int, float]:
    """The "your singing + generated backing" mix (real, pure stdlib): decode
    both WAV stems to mono PCM16, resample the vocal to the bed's rate,
    loudness-normalize both toward `target_dbfs`, duck the bed under the vocal
    (`bed_duck_db`), and sum them with the vocal starting at `offset_s` (plus
    an optional `vocal_gain_db` trim). Returns `(wav_bytes, sample_rate,
    duration_s)`.

    Decoding a COMPRESSED recorded vocal (webm/opus) to WAV first is the
    caller's job (`music._decode_vocal_to_wav_bytes`, the ffmpeg touchpoint) --
    this operates on WAV so the maths stay stdlib and sandbox-real."""
    bed_frames, bed_rate = read_wav_mono_pcm16(bed_wav_bytes)
    voc_frames, voc_rate = read_wav_mono_pcm16(vocal_wav_bytes)
    if voc_rate != bed_rate:
        voc_frames = resample_pcm16_mono(voc_frames, voc_rate, bed_rate)
    bed_frames, _ = pcm16_normalize(bed_frames, target_dbfs, max_boost_db=max_boost_db)
    voc_frames, _ = pcm16_normalize(voc_frames, target_dbfs, max_boost_db=max_boost_db)
    offset_samples = int(round(max(0.0, offset_s) * bed_rate))
    mixed = pcm16_mix(
        bed_frames,
        voc_frames,
        offset_samples=offset_samples,
        bed_gain_db=bed_duck_db,
        vocal_gain_db=vocal_gain_db,
    )
    wav = pcm16_to_wav_bytes(mixed, bed_rate)
    return wav, bed_rate, probe_wav_duration_s(wav)


def _clamp16(value: int) -> int:
    """Clamp an int sample to the signed 16-bit range."""
    if value > _PCM16_MAX:
        return _PCM16_MAX
    if value < _PCM16_MIN:
        return _PCM16_MIN
    return value
