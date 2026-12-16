"""clip_io.py -- short clips in and out of plain frames, with ffmpeg (no model).

Virtual Staging's pan-and-zoom clip and Video Studio's Style filters both make
a clip in code, one frame at a time. This module is their one way to the disk:

  Mp4Writer   frames (BGR arrays) -> H.264 mp4 (yuv420p, faststart), piped to
              ffmpeg as they are made, so a clip is never held in memory. With
              `audio_from`, the source clip's sound goes into the same file.
  ClipReader  a video's frames (BGR arrays), piped out of ffmpeg one at a time.
  probe_video its size as a viewer sees it, frame rate, length and sound.
  run_ffmpeg  any other ffmpeg step, with a time limit and ffmpeg's own words
              when it fails.
  write_webp  the fallback when the machine has no ffmpeg: an animated WebP.

A job that is cancelled (`backend/job_context.py`) stops at the next frame:
leaving either context manager through an exception kills its ffmpeg and
deletes the half-written file. An ffmpeg that hangs is stopped at once on a
cancel, and otherwise after `config.FFMPEG_FRAME_TIMEOUT_S` on one frame.

The mp4 is tagged and converted as BT.709, the colours every player assumes
for HD video. Without that ffmpeg converts as BT.601 and the clip's colours
drift from the photo's.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator, Optional, Tuple

from backend import config, job_context

if TYPE_CHECKING:  # numpy / PIL are imported lazily, like the other engine modules
    import numpy as np

log = logging.getLogger("offline_ai.clip_io")


# swscale's default rounding darkens a picture by 1-3 levels each way; these
# flags keep the round trip's mean within 0.1 of a level.
_ACCURATE = "accurate_rnd+full_chroma_int+full_chroma_inp"


class ClipError(RuntimeError):
    """A clip could not be read or written."""


class FfmpegMissingError(ClipError):
    """There is no ffmpeg on PATH."""


STILL_PNG = ("this PNG is a still picture, it isn't animated. Choose a video, or an animated PNG, GIF or WebP")


def is_animated_png(data: bytes) -> bool:
    """Whether a PNG is animated: its `acTL` chunk stands before the picture itself. The
    name doesn't tell; browsers call every .png `image/png` (KI-242)."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    at = 8
    while at + 8 <= len(data):
        length, kind = int.from_bytes(data[at:at + 4], "big"), data[at + 4:at + 8]
        if kind in (b"acTL", b"IDAT", b"IEND"):
            return kind == b"acTL"
        at += length + 12  # its length, its name, the content and the checksum
    return False


def ffmpeg_path() -> Optional[str]:
    return shutil.which("ffmpeg")


def even(value: float) -> int:
    """`value` as an even pixel count: yuv420p needs even frame sizes."""
    return max(2, int(round(value)) // 2 * 2)


def _tail(stream) -> str:
    """The end of what ffmpeg wrote to `stream`, for an error message."""
    stream.seek(0)
    return stream.read().decode("utf-8", "replace").strip()[-400:]


class _Ffmpeg:
    """One ffmpeg process whose stderr goes to a temp file (a pipe nobody reads
    would fill up and stall it). `what` names the step for the user."""

    def __init__(self, args: list, *, what: str, **popen) -> None:
        exe = ffmpeg_path()
        if exe is None:
            raise FfmpegMissingError("ffmpeg was not found on PATH")
        self.what = what
        self._stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            [exe, "-hide_banner", "-loglevel", "error", "-nostdin", *args],
            stderr=self._stderr, **popen,
        )

    @contextlib.contextmanager
    def waiting(self, limit_s: float) -> Iterator[None]:
        """Round a wait on this ffmpeg (a frame in or out, or its end). Such a wait can't
        be broken off itself, so ffmpeg is stopped, which ends it, when it takes longer
        than `limit_s` or the job is cancelled (KI-201: a hanging ffmpeg held its job
        forever, and Cancel did nothing)."""
        too_long = threading.Event()

        def give_up() -> None:
            too_long.set()
            self.process.kill()

        timer = threading.Timer(limit_s, give_up)
        timer.daemon = True
        timer.start()
        forget = job_context.on_cancel(self.process.kill)
        try:
            yield
        finally:
            timer.cancel()
            forget()
            job_context.check_cancelled()
            if too_long.is_set():
                raise ClipError(f"{self.what} got stuck for {_minutes(limit_s)}, so it was "
                                "stopped. Try again, or try a shorter clip.")

    def finish(self) -> Tuple[int, str]:
        with self.waiting(config.FFMPEG_TIMEOUT_S):
            code = self.process.wait()
        text = _tail(self._stderr)
        self._stderr.close()
        return code, text

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._stderr.close()


def run_ffmpeg(args: list, *, what: str, timeout_s: Optional[float] = None) -> None:
    """Run ffmpeg with `args` to its end. `what` names the step for the user.

    It is stopped, with a `ClipError`, when it takes longer than `timeout_s`
    (default `config.FFMPEG_TIMEOUT_S`; KI-006: a stuck ffmpeg held its job
    forever), and right away when the job is cancelled. When it fails the error
    carries what it said."""
    limit = config.FFMPEG_TIMEOUT_S if timeout_s is None else float(timeout_s)
    ffmpeg = _Ffmpeg(args, what=what, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    stop_at = time.monotonic() + limit
    try:
        while True:
            job_context.check_cancelled()
            with contextlib.suppress(subprocess.TimeoutExpired):
                ffmpeg.process.wait(timeout=0.2)
                break
            if time.monotonic() > stop_at:
                raise ClipError(f"{what} took longer than {_minutes(limit)}, so it was "
                                "stopped. Try a shorter clip.")
    except BaseException:
        ffmpeg.kill()
        raise
    code, text = ffmpeg.finish()
    if code != 0:
        for arg in args:  # file names, not where this computer keeps them
            if "/" in arg or "\\" in arg:
                text = text.replace(arg, Path(arg).name)
        log.warning("%s failed (ffmpeg exit code %d): %s", what, code, text)
        raise ClipError(f"{what} failed: {text.splitlines()[-1] if text else f'exit code {code}'}")


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} minutes" if seconds >= 120 else f"{seconds:g} seconds"


class Mp4Writer:
    """`with Mp4Writer(path, (w, h), fps) as out: out.write(bgr_frame)`."""

    def __init__(
        self, path: Path, size: Tuple[int, int], fps: float, *,
        audio_from: Optional[Path] = None, crf: int = 17,
    ) -> None:
        self.path = Path(path)
        self.width, self.height = int(size[0]), int(size[1])
        if self.width % 2 or self.height % 2:
            raise ClipError(f"an mp4 needs an even frame size, not {self.width}x{self.height}")
        self.frames = 0
        args = [
            "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}", "-r", f"{float(fps):.6f}", "-i", "pipe:0",
        ]
        if audio_from is not None:
            args += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0"]
        args += [
            "-vf", f"scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+{_ACCURATE}",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
        ]
        if audio_from is not None:
            # apad + -shortest: the pictures decide the length, whether the
            # source's sound is longer (a capped clip) or a little shorter.
            args += ["-af", "apad", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        args += ["-movflags", "+faststart", str(self.path)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ffmpeg = _Ffmpeg(args, what="Writing the clip", stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL)

    def write(self, frame: "np.ndarray") -> None:
        job_context.check_cancelled()
        if frame.shape != (self.height, self.width, 3):
            raise ClipError(f"frame {self.frames} is {frame.shape}, not "
                            f"{(self.height, self.width, 3)}")
        try:
            with self._ffmpeg.waiting(config.FFMPEG_FRAME_TIMEOUT_S):
                self._ffmpeg.process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as exc:
            _code, text = self._ffmpeg.finish()
            self.path.unlink(missing_ok=True)
            raise ClipError(f"ffmpeg stopped while writing the clip: {text or exc}") from exc
        self.frames += 1

    def __enter__(self) -> "Mp4Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            with contextlib.suppress(ValueError):  # finish() may have run already
                self._ffmpeg.kill()
            with contextlib.suppress(OSError):  # after the kill: closing can wait on a stuck one
                self._ffmpeg.process.stdin.close()
            self.path.unlink(missing_ok=True)
            return
        try:
            with contextlib.suppress(BrokenPipeError):
                with self._ffmpeg.waiting(config.FFMPEG_FRAME_TIMEOUT_S):
                    self._ffmpeg.process.stdin.close()  # the last frames still go out here
            code, text = self._ffmpeg.finish()
        except (ClipError, job_context.JobCancelledError):
            self._ffmpeg.kill()
            self.path.unlink(missing_ok=True)
            raise
        if code != 0 or not self.path.is_file():
            self.path.unlink(missing_ok=True)
            raise ClipError(f"ffmpeg could not write the clip: {text or f'exit code {code}'}")


@dataclass(frozen=True)
class VideoInfo:
    """What ffprobe says about a video file, as a viewer sees it: `width` and
    `height` are after the rotation a phone stores beside the picture."""

    width: int
    height: int
    fps: float
    frames: int
    seconds: float
    has_audio: bool


def _rate(text: str) -> float:
    number, _, divisor = str(text or "").partition("/")
    try:
        return float(number) / float(divisor or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: Path) -> Optional[VideoInfo]:
    """The video's shape, or None if ffprobe is missing or can't read the file."""
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=60,
        ).stdout
        data = json.loads(out)
        video = next(s for s in data["streams"] if s.get("codec_type") == "video")
        width, height = int(video["width"]), int(video["height"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration):
        log.warning("ffprobe could not read %s", Path(path).name)
        return None
    turns = [video.get("tags", {}).get("rotate")]
    turns += [side.get("rotation") for side in video.get("side_data_list", [])]
    with contextlib.suppress(ValueError, TypeError):
        turn = next((float(t) for t in turns if t is not None), 0.0)
        if round(abs(turn)) % 180 == 90:
            width, height = height, width  # ffmpeg turns the frames upright as it decodes
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or 24.0
    seconds = 0.0
    for source in (video.get("duration"), data.get("format", {}).get("duration")):
        with contextlib.suppress(ValueError, TypeError):
            seconds = seconds or float(source)
    frames = 0
    with contextlib.suppress(ValueError, TypeError):
        frames = int(video.get("nb_frames") or 0)
    frames = frames or max(1, int(round(seconds * fps)))
    return VideoInfo(
        width=width, height=height, fps=fps, frames=frames, seconds=seconds or frames / fps,
        has_audio=any(s.get("codec_type") == "audio" for s in data["streams"]),
    )


def is_uneven(path: Path, fps: float, *, max_frames: int) -> bool:
    """Whether the frames come at varying times, as a phone records them: then
    playing every frame at `fps` puts the picture out of step with the sound by a
    frame or more somewhere in the first `max_frames` (KI-021). False when ffprobe
    can't say."""
    exe = shutil.which("ffprobe")
    if exe is None or fps <= 0:
        return False
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
             "-of", "csv=p=0", str(path)],
            check=True, capture_output=True, text=True, timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    times = []
    for line in out.split():
        with contextlib.suppress(ValueError):
            times.append(float(line.rstrip(",")))
    times = sorted(times)[:max(1, int(max_frames))]
    return any(abs(at - times[0] - i / fps) > 1.0 / fps for i, at in enumerate(times))


def even_rate(fps: float) -> str:
    """The ffmpeg filter that gives a clip a constant `fps`, repeating or leaving out
    frames so that each is shown at its own time."""
    return f"fps=fps={float(fps):.6f}"


def constant_rate_copy(src: Path, dest: Path, *, fps: float, max_frames: int) -> Path:
    """`src` as an mp4 at a constant `fps`, with its sound, cut after `max_frames`."""
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", f"{even_rate(fps)},crop=trunc(iw/2)*2:trunc(ih/2)*2",
        "-frames:v", str(max(1, int(max_frames))),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest),
    ], what="Reading the clip")
    return dest


class ClipReader:
    """Iterate a video's frames as BGR arrays of `size`, at most `max_frames`.
    Every decoded frame is kept, unless `constant_fps` asks for a steady frame rate
    (`is_uneven`)."""

    def __init__(self, path: Path, size: Tuple[int, int], *, max_frames: int,
                 constant_fps: Optional[float] = None) -> None:
        self.width, self.height = int(size[0]), int(size[1])
        self._ffmpeg = _Ffmpeg(
            [
                "-i", str(path), "-map", "0:v:0", "-vsync", "0",
                "-frames:v", str(max(1, int(max_frames))),
                "-vf", (f"{even_rate(constant_fps)}," if constant_fps else "")
                + f"scale={self.width}:{self.height}:flags=lanczos+{_ACCURATE}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ],
            what="Reading the clip", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        )

    def __iter__(self) -> Iterator["np.ndarray"]:
        import numpy as np

        count = self.width * self.height * 3
        while True:
            job_context.check_cancelled()
            with self._ffmpeg.waiting(config.FFMPEG_FRAME_TIMEOUT_S):
                data = self._ffmpeg.process.stdout.read(count)
            if len(data) < count:
                return
            yield np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3).copy()

    def __enter__(self) -> "ClipReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._ffmpeg.process.stdout.close()
        self._ffmpeg.kill()


def write_webp(frames: Iterable["np.ndarray"], path: Path, fps: float) -> int:
    """Write BGR `frames` as a looping animated WebP (the fallback without
    ffmpeg; it holds every frame in memory, so keep them small). Returns the
    frame count."""
    from PIL import Image

    images = []
    for frame in frames:
        job_context.check_cancelled()
        images.append(Image.fromarray(frame[:, :, ::-1]))
    if not images:
        raise ClipError("there are no frames to write")
    buffer = io.BytesIO()
    # Whole-millisecond durations that add up to the clip's true length.
    ends = [round(1000.0 * (i + 1) / float(fps)) for i in range(len(images))]
    # kmax=1: every frame whole. By default WebP stores only what it thinks has
    # changed, which smears a slow move.
    images[0].save(
        buffer, format="WEBP", save_all=True, append_images=images[1:], loop=0,
        duration=[b - a for a, b in zip([0, *ends], ends)],
        method=1, quality=82, kmin=0, kmax=1,
    )
    job_context.check_cancelled()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return len(images)
