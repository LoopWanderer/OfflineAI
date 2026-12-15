"""Video Studio's Style looks (backend/products/video_studio/filters.py): pure image
filters, so every test here runs the real code on small drawn frames."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend import config
from backend.products.video_studio import filters

LOOKS = list(filters.LOOKS)
SIZE = (160, 96)


def _scene(shift: float = 0.0, noise: int = 0) -> np.ndarray:
    """A small drawn scene: a shaded wall, a 'face', a dark bar, a red shape."""
    w, h = SIZE
    ramp = np.linspace(150, 225, w, dtype=np.float32)
    frame = np.repeat(np.stack([ramp * 0.8, ramp * 0.9, ramp], -1)[None], h, 0).astype(np.uint8)
    cv2.circle(frame, (int(60 + shift), 45), 22, (90, 120, 190), -1, cv2.LINE_AA)
    cv2.circle(frame, (int(52 + shift), 40), 3, (20, 20, 30), -1, cv2.LINE_AA)
    cv2.circle(frame, (int(68 + shift), 40), 3, (20, 20, 30), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (110, 10), (118, 90), (30, 40, 35), -1)
    cv2.rectangle(frame, (128, 55), (152, 85), (40, 30, 200), -1)
    if noise:
        grain = np.random.default_rng(noise).normal(0, 2.0, frame.shape)
        frame = np.clip(frame + grain, 0, 255).astype(np.uint8)
    return frame


def _run(look, frames, strength=0.5, **options):
    style = filters.StyleFilter(look, strength, SIZE, frames[:3], **options)
    return [style(frame) for frame in frames]


def _change(a, b) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def test_the_six_looks_are_the_ones_the_page_offers():
    assert LOOKS == list(config.VIDEO_STUDIO_STYLE_PRESETS)
    assert set(LOOKS) == {"cinematic", "watercolor", "oil_painting", "comic_ink", "vector",
                          "cartoon"}
    assert filters.PALETTE_LOOKS <= set(LOOKS)


@pytest.mark.parametrize("look", LOOKS)
def test_a_look_keeps_the_size_and_changes_the_picture(look):
    frame = _scene()
    out = _run(look, [frame])[0]
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert _change(out, frame) > 2.0
    # The scene is still there: the same layout, light where it was light.
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (16, 10),
                        interpolation=cv2.INTER_AREA).ravel() for f in (frame, out)]
    assert np.corrcoef(*small)[0, 1] > 0.8


@pytest.mark.parametrize("look", LOOKS)
def test_the_same_clip_gives_the_same_result(look):
    frames = [_scene(i * 2.0) for i in range(4)]
    for a, b in zip(_run(look, frames), _run(look, frames)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("look", LOOKS)
def test_a_still_scene_does_not_flicker(look):
    """The point of the whole module: sensor noise must not become shimmer. The
    first frames are left out: the time average needs a moment to settle."""
    frames = [_scene(noise=i + 1) for i in range(12)]
    out = _run(look, frames, strength=1.0)
    styled = np.mean([_change(a, b) for a, b in zip(out[5:], out[6:])])
    source = np.mean([_change(a, b) for a, b in zip(frames[5:], frames[6:])])
    assert source > 1.5
    assert styled < 0.6, f"{look}: {styled:.2f} levels a frame (the source's noise: {source:.2f})"


@pytest.mark.parametrize("look", LOOKS)
def test_an_identical_frame_gives_an_identical_frame(look):
    out = _run(look, [_scene()] * 5)
    assert _change(out[3], out[4]) < 0.05


@pytest.mark.parametrize("look", LOOKS)
def test_the_strength_slider_goes_from_subtle_to_strong(look):
    frame = _scene()
    subtle, middle, strong = (_run(look, [frame], strength=s)[0] for s in (0.0, 0.5, 1.0))
    assert _change(subtle, frame) < _change(strong, frame)
    assert _change(subtle, strong) > _change(subtle, middle) > 0.2


@pytest.mark.parametrize("look", LOOKS)
def test_nothing_of_the_old_scene_shows_after_a_cut(look):
    before, after = _scene(), 255 - _scene()
    samples = [before, after]
    cut = filters.StyleFilter(look, 0.5, SIZE, samples)
    for frame in (before, before, before, after):
        last = cut(frame)
    fresh = filters.StyleFilter(look, 0.5, SIZE, samples)(after)
    assert _change(last, fresh) < 0.05


def test_what_moves_is_not_smeared():
    """The time average must let go where something moves."""
    frames = [_scene(i * 4.0) for i in range(8)]
    out = _run("cinematic", frames)[-1]
    alone = filters.StyleFilter("cinematic", 0.5, SIZE, frames[:1])(frames[-1])
    assert _change(out, alone) < 1.0


def test_the_cinema_bars_are_black_and_the_size_stays():
    out = _run("cinematic", [_scene()], letterbox=True)[0]
    bar = round((SIZE[1] - SIZE[0] / 2.39) / 2)
    assert out.shape[:2] == SIZE[::-1] and bar > 5
    assert not out[:bar].any() and not out[-bar:].any()
    assert out[bar + 2:-bar - 2].mean() > 60


def test_bars_on_a_clip_that_is_already_wide_do_nothing():
    wide = np.full((40, 160, 3), 128, np.uint8)
    style = filters.StyleFilter("cinematic", 0.5, (160, 40), letterbox=True)
    assert style(wide).min() > 0


def test_a_palette_look_needs_sample_frames():
    with pytest.raises(ValueError, match="sample frames"):
        filters.StyleFilter("vector", 0.5, SIZE)


def test_the_flat_looks_are_flat():
    """Flat vector leaves a handful of colours; the photo's shading has many."""
    def colours(img):
        return len(np.unique((img >> 4).reshape(-1, 3), axis=0))

    frame = _scene(noise=3)
    assert colours(_run("vector", [frame], strength=1.0)[0]) < colours(frame) * 0.6


def test_the_ink_looks_draw_dark_outlines():
    """The edge of a pale disc on a pale wall, where the photo has nothing dark."""
    frame = np.full((SIZE[1], SIZE[0], 3), 215, np.uint8)
    cv2.circle(frame, (80, 48), 25, (150, 165, 180), -1, cv2.LINE_AA)
    for look in ("comic_ink", "cartoon"):
        assert _run(look, [frame], strength=1.0)[0].min() < 70 < frame.min(), look
