"""backend/clip_io.py: clips in and out of plain frames with ffmpeg."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from backend import clip_io, job_context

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
