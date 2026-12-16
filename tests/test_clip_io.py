"""backend/clip_io.py: clips in and out of plain frames with ffmpeg."""

from __future__ import annotations

import contextlib
import io
import signal
import subprocess
import threading
import time

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from backend import clip_io, config, job_context

needs_ffmpeg = pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")


def _frames(count: int, width: int = 160, height: int = 96):
    """Smooth, distinct frames: a horizontal ramp that brightens over time."""
    ramp = np.linspace(40, 200, width, dtype=np.float32)
    for i in range(count):
        frame = np.empty((height, width, 3), np.uint8)
        frame[:] = np.clip(ramp[None, :, None] + 2 * i, 0, 255).astype(np.uint8)
        yield frame


def _write(path, count=12, fps=24, **kwargs):
    with clip_io.Mp4Writer(path, (160, 96), fps, **kwargs) as out:
        for frame in _frames(count):
            out.write(frame)
    return path


@pytest.fixture
def sound(tmp_path):
    """A clip with sound, 1 s long (24 frames)."""
    silent = _write(tmp_path / "silent.mp4", count=24)
    path = tmp_path / "sound.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1", "-c:v", "copy", "-c:a", "aac", str(path)], check=True)
    return path


@needs_ffmpeg
def test_an_mp4_round_trip_keeps_the_frames_and_their_colours(tmp_path):
    path = _write(tmp_path / "clip.mp4")
    info = clip_io.probe_video(path)
    assert (info.width, info.height, info.frames, info.fps, info.has_audio) == (160, 96, 12, 24.0, False)
    with clip_io.ClipReader(path, (160, 96), max_frames=100) as reader:
        got = list(reader)
    assert len(got) == 12
    for want, have in zip(_frames(12), got):
        # The mean stays put: ffmpeg's default rounding darkened it by 2-5 levels.
        assert abs(have.astype(float).mean() - want.mean()) < 0.6
        assert np.abs(have.astype(float) - want).mean() < 2.0


@needs_ffmpeg
def test_the_mp4_plays_everywhere_and_starts_before_it_is_downloaded(tmp_path):
    path = _write(tmp_path / "clip.mp4")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,color_space", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True).stdout.split()
    assert out == ["h264", "yuv420p", "bt709"]
    data = path.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")  # faststart


@needs_ffmpeg
def test_the_reader_stops_at_the_frame_cap_and_scales(tmp_path):
    path = _write(tmp_path / "clip.mp4")
    with clip_io.ClipReader(path, (80, 48), max_frames=5) as reader:
        got = list(reader)
    assert len(got) == 5 and got[0].shape == (48, 80, 3)


@needs_ffmpeg
@pytest.mark.parametrize("count", [10, 24, 30])
def test_the_sources_sound_goes_in_and_the_pictures_decide_the_length(tmp_path, sound, count):
    # Shorter than the sound (a capped clip), the same, and longer than it.
    path = _write(tmp_path / "out.mp4", count=count, audio_from=sound)
    info = clip_io.probe_video(path)
    assert info.has_audio is True and info.frames == count
    assert info.seconds == pytest.approx(count / 24, abs=0.06)


@needs_ffmpeg
def test_a_phone_clip_stored_sideways_is_measured_upright(tmp_path):
    flat = _write(tmp_path / "flat.mp4")
    turned = tmp_path / "turned.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(flat), "-c", "copy",
                    "-metadata:s:v:0", "rotate=90", str(turned)], check=True)
    info = clip_io.probe_video(turned)
    assert (info.width, info.height) == (96, 160)


@needs_ffmpeg
def test_a_failure_leaves_no_half_written_clip_and_no_ffmpeg(tmp_path):
    path = tmp_path / "clip.mp4"
    with pytest.raises(RuntimeError, match="boom"):
        with clip_io.Mp4Writer(path, (160, 96), 24) as out:
            out.write(next(_frames(1)))
            raise RuntimeError("boom")
    assert not path.exists()
    assert out._ffmpeg.process.poll() is not None


@needs_ffmpeg
def test_a_cancelled_job_stops_writing_and_reading(tmp_path):
    path = _write(tmp_path / "clip.mp4")
    ticket = job_context.open_ticket("image_studio", job_id="x")
    with job_context.bound(ticket):
        ticket.cancelled.set()
        with pytest.raises(job_context.JobCancelledError):
            with clip_io.Mp4Writer(tmp_path / "new.mp4", (160, 96), 24) as out:
                out.write(next(_frames(1)))
        with pytest.raises(job_context.JobCancelledError):
            with clip_io.ClipReader(path, (160, 96), max_frames=5) as reader:
                list(reader)
    assert not (tmp_path / "new.mp4").exists()


def test_a_file_that_is_no_video_is_none_not_a_crash(tmp_path):
    path = tmp_path / "x.mp4"
    path.write_bytes(b"not a video")
    assert clip_io.probe_video(path) is None


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_an_animated_png_is_told_by_its_content(mode):
    """KI-242: browsers call every .png `image/png`, animated or not."""
    pictures = [Image.new("RGB", (40, 30), (i, 60, 90)).convert(mode) for i in (10, 120, 230)]

    def png(**settings):
        buf = io.BytesIO()
        pictures[0].save(buf, "PNG", **settings)
        return buf.getvalue()

    animated, still = png(save_all=True, append_images=pictures[1:], duration=100), png()
    assert clip_io.is_animated_png(animated) and not clip_io.is_animated_png(still)
    # The letters "acTL" somewhere in the picture or its notes make no animation; nor does rubbish.
    notes = PngInfo()
    notes.add_text("comment", "acTL")
    for data in (png(pnginfo=notes), animated[:20], b"", b"acTL", b"GIF89a" + animated):
        assert not clip_io.is_animated_png(data)


def test_without_ffmpeg_the_writer_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io, "ffmpeg_path", lambda: None)
    with pytest.raises(clip_io.FfmpegMissingError):
        clip_io.Mp4Writer(tmp_path / "x.mp4", (160, 96), 24)


def test_the_webp_fallback_animates_for_the_clips_length(tmp_path):
    from PIL import Image, ImageSequence

    path = tmp_path / "clip.webp"
    noise = np.random.default_rng(1).integers(0, 255, (15, 96, 160, 3), np.uint8)  # it merges flat frames
    assert clip_io.write_webp(iter(noise), path, 15) == 15
    durations = []
    with Image.open(path) as im:
        for frame in ImageSequence.Iterator(im):
            frame.load()
            durations.append(frame.info["duration"])
    assert len(durations) == 15 and sum(durations) == 1000


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["faceswap", "upscale"])
def test_an_upright_phone_clip_is_not_squashed(tmp_path, mode):
    """KI-171: a phone stores an upright clip sideways with a rotation beside it.
    Face swap and Upscale took the stored size, so a clip above their size cap had
    its upright frames squeezed into a sideways one."""
    from backend.products.video_studio import faceswap, upscale

    module = {"faceswap": faceswap, "upscale": upscale}[mode]
    flat = tmp_path / "flat.mp4"
    with clip_io.Mp4Writer(flat, (1920, 1080), 24) as out:
        for _ in range(3):
            out.write(np.zeros((1080, 1920, 3), np.uint8))
    phone = tmp_path / "phone.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(flat), "-c", "copy",
                    "-metadata:s:v:0", "rotate=90", str(phone)], check=True)
    info = module.probe_clip(phone)
    assert (info.width, info.height, info.frames) == (1080, 1920, 3)
    capped = {"faceswap": lambda: faceswap._capped_working_size(info),
              "upscale": lambda: upscale._capped_source_size(info)}[mode]()
    assert capped[0] / capped[1] == pytest.approx(1080 / 1920, abs=0.01)


# ---- a time limit, uneven frame times (KI-006, KI-021) ----------------------


@pytest.fixture
def stuck_ffmpeg(tmp_path, monkeypatch):
    """An `ffmpeg` that never comes back."""
    exe = tmp_path / "ffmpeg"
    exe.write_text("#!/bin/sh\nexec sleep 60\n")
    exe.chmod(0o755)
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: str(exe))
    return exe


def test_a_stuck_ffmpeg_is_stopped_and_the_user_is_told(stuck_ffmpeg):
    start = time.monotonic()
    with pytest.raises(clip_io.ClipError, match="Reading the clip took longer than 0.5 seconds"):
        clip_io.run_ffmpeg(["-i", "x"], what="Reading the clip", timeout_s=0.5)
    assert time.monotonic() - start < 5


def test_the_default_limit_is_the_config_value(stuck_ffmpeg, monkeypatch):
    monkeypatch.setattr(clip_io.config, "FFMPEG_TIMEOUT_S", 0.3)
    with pytest.raises(clip_io.ClipError, match="took longer"):
        clip_io.run_ffmpeg(["-i", "x"], what="Reading the clip")


def test_a_cancelled_job_does_not_wait_for_ffmpeg(stuck_ffmpeg):
    ticket = job_context.open_ticket("video_studio")
    outcome = {}

    def work():
        with job_context.bound(ticket):
            try:
                clip_io.run_ffmpeg(["-i", "x"], what="Reading the clip")
            except job_context.JobCancelledError:
                outcome["cancelled"] = True

    worker = threading.Thread(target=work)
    worker.start()
    time.sleep(0.4)
    job_context.cancel_product("video_studio")
    worker.join(5)
    assert not worker.is_alive() and outcome == {"cancelled": True}


@needs_ffmpeg
def test_a_failure_carries_what_ffmpeg_said(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(clip_io.ClipError, match="^Reading the clip failed: broken.mp4: Invalid data"):
        clip_io.run_ffmpeg(["-i", str(broken), str(tmp_path / "out.mp4")], what="Reading the clip")


def uneven_clip(path, *, sound=False):
    """A phone-like clip: 20 frames at 20 fps, then 20 at 10 fps. 3 s, 40 frames,
    so 13.3 fps on average. Frame `i` has brightness 20 + 5 * i."""
    frames = path.with_suffix(".raw.mp4")
    with clip_io.Mp4Writer(frames, (160, 96), 20) as out:
        for i in range(40):
            out.write(np.full((96, 160, 3), 20 + 5 * i, np.uint8))
    args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(frames)]
    if sound:
        args += ["-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:a", "aac"]
    args += ["-vf", "setpts=if(lt(N\\,20)\\,N*0.05\\,1+(N-20)*0.1)/TB", "-vsync", "vfr",
             "-c:v", "libx264", "-crf", "12", str(path)]
    subprocess.run(args, check=True)
    return path


@needs_ffmpeg
def test_uneven_frame_times_are_noticed_and_even_ones_are_not(tmp_path, sound):
    phone = uneven_clip(tmp_path / "phone.mp4")
    info = clip_io.probe_video(phone)
    assert info.frames == 40 and info.fps == pytest.approx(13.7, abs=0.5)
    assert clip_io.is_uneven(phone, info.fps, max_frames=300)
    assert not clip_io.is_uneven(sound, 24.0, max_frames=300)
    ntsc = _write(tmp_path / "ntsc.mp4", count=60, fps=30000 / 1001)
    assert not clip_io.is_uneven(ntsc, clip_io.probe_video(ntsc).fps, max_frames=300)


@needs_ffmpeg
def test_the_reader_can_put_every_frame_back_at_its_own_time(tmp_path):
    phone = uneven_clip(tmp_path / "phone.mp4")
    fps = clip_io.probe_video(phone).fps

    def brightness_at(seconds, **kwargs):
        with clip_io.ClipReader(phone, (160, 96), max_frames=300, **kwargs) as reader:
            frames = list(reader)
        return float(frames[min(len(frames) - 1, int(seconds * fps))].mean())

    # One second in, frame 20 is on screen (brightness 120); played back at the
    # average rate without the correction it is frame 13.
    assert brightness_at(1.0, constant_fps=fps) == pytest.approx(120, abs=8)
    assert brightness_at(1.0) < 95


@needs_ffmpeg
def test_a_constant_rate_copy_keeps_the_length_and_the_sound(tmp_path):
    phone = uneven_clip(tmp_path / "phone.mp4", sound=True)
    info = clip_io.probe_video(phone)
    copy = clip_io.constant_rate_copy(phone, tmp_path / "copy.mp4", fps=info.fps, max_frames=300)
    after = clip_io.probe_video(copy)
    assert after.has_audio and after.fps == pytest.approx(info.fps, abs=0.05)
    assert after.seconds == pytest.approx(3.0, abs=0.2)
    assert not clip_io.is_uneven(copy, after.fps, max_frames=300)


# -- an ffmpeg that hangs (KI-201) -----------------------------------------------------


def _in_time(work, process_of, seconds=15):
    """Run `work` in a thread of its own, so that a wait without an end fails the test
    instead of holding up the suite."""
    ended = []

    def run():
        try:
            work()
            ended.append(None)
        except BaseException as exc:  # noqa: BLE001
            ended.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    with contextlib.suppress(Exception):
        process_of().kill()
    assert ended, f"still waiting on ffmpeg after {seconds} s"
    return ended[0]


def _hang(ffmpeg):
    ffmpeg.process.send_signal(signal.SIGSTOP)
    return ffmpeg


can_hang = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs a POSIX system")


def _write_into_a_hanging_ffmpeg(path, seen):
    with clip_io.Mp4Writer(path, (160, 96), 24) as out:
        seen.append(_hang(out._ffmpeg))
        for frame in _frames(50):
            out.write(frame)


def _read_from_a_hanging_ffmpeg(path, seen):
    with clip_io.ClipReader(path, (160, 96), max_frames=100) as reader:
        seen.append(_hang(reader._ffmpeg))
        list(reader)


@can_hang
@needs_ffmpeg
@pytest.mark.parametrize("step", ["writing", "reading"])
def test_a_hanging_ffmpeg_ends_the_job_with_a_plain_message(tmp_path, monkeypatch, step):
    path = tmp_path / "clip.mp4"
    work = _write_into_a_hanging_ffmpeg
    if step == "reading":
        _write(path, count=60)
        work = _read_from_a_hanging_ffmpeg
    monkeypatch.setattr(config, "FFMPEG_FRAME_TIMEOUT_S", 0.5)
    seen = []
    error = _in_time(lambda: work(path, seen), lambda: seen[0].process)
    assert isinstance(error, clip_io.ClipError)
    assert f"{step.capitalize()} the clip got stuck for 0.5 seconds" in str(error)
    assert seen[0].process.poll() is not None
    assert path.exists() == (step == "reading")  # no half-written clip


@can_hang
@needs_ffmpeg
def test_an_ffmpeg_that_hangs_at_the_end_of_a_clip_is_stopped_too(tmp_path, monkeypatch):
    path, seen = tmp_path / "clip.mp4", []
    monkeypatch.setattr(config, "FFMPEG_TIMEOUT_S", 0.5)

    def work():
        with clip_io.Mp4Writer(path, (160, 96), 24) as out:
            out.write(next(_frames(1)))
            seen.append(_hang(out._ffmpeg))

    error = _in_time(work, lambda: seen[0].process)
    assert isinstance(error, clip_io.ClipError) and "got stuck" in str(error)
    assert not path.exists()


@can_hang
@needs_ffmpeg
@pytest.mark.parametrize("step", ["writing", "reading"])
def test_cancel_ends_a_job_whose_ffmpeg_hangs(tmp_path, step):
    path = tmp_path / "clip.mp4"
    work = _write_into_a_hanging_ffmpeg
    if step == "reading":
        _write(path, count=60)
        work = _read_from_a_hanging_ffmpeg
    ticket = job_context.open_ticket("video_studio", job_id="stuck")
    seen = []

    def job():
        with job_context.bound(ticket):
            threading.Timer(0.5, lambda: job_context.cancel_job("stuck")).start()
            work(path, seen)

    error = _in_time(job, lambda: seen[0].process)  # the limit for a frame is 60 s
    assert isinstance(error, job_context.JobCancelledError)
    assert seen[0].process.poll() is not None
