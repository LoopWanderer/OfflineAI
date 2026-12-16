"""redraw.py -- Style's AI-redrawn looks: a few frames redrawn by FLUX, then carried
over the rest of the clip with optical flow.

The filters (`filters.py`) can't make a look that changes shapes, such as anime. This
path does, in three steps (the owner's decision N, 2026-12-15):

1. Keyframes: the first and last frame of every scene and one every N frames between
   (`config.VIDEO_STUDIO_REDRAW_INTERVAL`). A cut starts a new scene (`find_scenes`).
2. FLUX redraws them, four to a picture (a 2x2 grid), held to the frames' own outlines by
   a ControlNet. Frames drawn in one picture come out as the same person in the same room;
   drawn one by one, each is somebody else. A scene's later pictures keep two finished
   tiles, its first keyframe and its latest, and redraw only the other two (`plan`).
   Each keyframe then gets the broad colours of its frame back (`keep_colours`).
3. `carry` gives every other frame both neighbouring keyframes, warped onto it along
   dense optical flow (DIS) and blended by distance in time. No model runs for these.

The prompt needs the local vision model's description of each scene (`describe`). FLUX
redraws most of what it is given, and without being told what it looks at it changed a
speaker's skin, hair and clothes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from backend import comfy_driver, config, job_context, vlm
from backend.products.video_studio import filters

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("offline_ai.video_studio.redraw")

RECIPE = Path(__file__).resolve().parent / "workflows" / "flux_keyframe.json"
SAMPLER_NODE = "3"
TILES = 4  # frames in one picture


class RedrawError(RuntimeError):
    """The clip could not be redrawn; the message is for the user."""


RELEASED_MSG = "Stopped: the GPU was released while the clip was being redrawn."


# ===========================================================================
# 1. Scenes, keyframes, pictures
# ===========================================================================


def find_scenes(frames: Sequence["np.ndarray"]) -> List[int]:
    """The index of every frame that starts a scene (0 included): where the colour
    histogram jumps from one frame to the next."""
    import cv2
    import numpy as np

    starts, before = [0], None
    for i, frame in enumerate(frames):
        job_context.check_cancelled()
        small = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
        now = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        # Blurred, so that a slow change of light doesn't jump from bin to bin.
        now = cv2.GaussianBlur(now.reshape(8, 64) / small[..., 0].size, (3, 3), 0)
        if before is not None and 0.5 * np.abs(now - before).sum() > config.VIDEO_STUDIO_REDRAW_CUT:
            starts.append(i)
        before = now
    return starts


def pick_keyframes(count: int, scenes: Sequence[int], every: int) -> List[int]:
    """Each scene's first and last frame, and evenly between them at most `every` apart."""
    keys = set()
    for first, end in zip(scenes, [*scenes[1:], count]):
        last = end - 1
        steps = max(1, -(-(last - first) // max(1, every)))
        keys.update(round(first + (last - first) * k / steps) for k in range(steps + 1))
    return sorted(keys)


@dataclass(frozen=True)
class Picture:
    """One 2x2 picture for FLUX: the keyframes it redraws, beside the already redrawn
    ones it keeps (`held`) so that the new ones match them."""

    scene: int
    held: Tuple[int, ...]
    new: Tuple[int, ...]

    @property
    def cells(self) -> Tuple[int, ...]:
        """The four tiles; a short last picture repeats its last keyframe."""
        shown = self.held + self.new
        return shown + shown[-1:] * (TILES - len(shown))


def plan(count: int, scenes: Sequence[int], keys: Sequence[int]) -> List[Picture]:
    pictures = []
    for scene, (first, end) in enumerate(zip(scenes, [*scenes[1:], count])):
        todo = [k for k in keys if first <= k < end]
        pictures.append(Picture(scene, (), tuple(todo[:TILES])))
        done, todo = todo[:TILES], todo[TILES:]
        while todo:
            pictures.append(Picture(scene, (done[0], done[-1]), tuple(todo[:TILES - 2])))
            done, todo = done + todo[:TILES - 2], todo[TILES - 2:]
    return pictures


def working_size(width: int, height: int) -> Tuple[int, int]:
    """The size of one tile: the clip's shape, both sides a multiple of 16."""
    scale = min(1.0, config.VIDEO_STUDIO_REDRAW_EDGE / float(max(width, height)))
    return tuple(max(64, int(round(side * scale / 16)) * 16) for side in (width, height))


# ===========================================================================
# 2. What is in the scene, and redrawing it
# ===========================================================================

_SCENE_PROMPT = (
    "Describe this video frame for an artist who will redraw it. One sentence, at most 60 "
    "words. Say what or who is in it and where they are in the picture. For each person give "
    "their apparent age group, hair (or bald), facial hair, glasses, clothes with colours, and "
    "what they are doing. Then the place, its colours and the main objects behind. Do not guess "
    "names, and do not mention the camera, the photo's style or its quality."
)
# Asked on its own: in a free description the model leaves the skin tone out, and FLUX
# then picks one.
_SKIN_PROMPT = (
    "An artist will redraw this video frame and must keep its colours. Answer with JSON only: "
    '{"people": [{"skin_colour": "one of: very dark brown, dark brown, medium brown, light '
    'brown, tan, fair"}]}. List only the people who are large in the picture, the largest '
    "first, at most 3; use [] if there are none. Skin colour means the colour seen in the picture."
)
_SKIN_TONES = ("very dark brown", "dark brown", "medium brown", "light brown", "tan", "fair")


def _ask(prompt: str, frame: "np.ndarray", max_tokens: int) -> str:
    import cv2

    picture = cv2.imencode(".png", frame)[1].tobytes()
    message = vlm.make_image_message(prompt, vlm.image_bytes_to_data_url(picture, "image/png"))
    reply = asyncio.run(vlm.get_client().chat(
        [message], max_tokens=max_tokens, temperature=0.2, max_images=1))
    return " ".join((reply or "").split())


def _skin_tone(reply: str) -> str:
    """The first person's skin tone from the JSON reply, or "" (nobody, or no JSON)."""
    found = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        people = json.loads(found.group(0))["people"] if found else []
        tone = str(people[0]["skin_colour"]).strip().lower() if people else ""
    except (ValueError, KeyError, TypeError, IndexError):
        return ""
    return tone if tone in _SKIN_TONES else ""


def describe(frame: "np.ndarray") -> str:
    """What the local vision model sees in a scene's first frame, for the prompt."""
    job_context.check_cancelled()
    said = _ask(_SCENE_PROMPT, frame, 160)
    job_context.check_cancelled()
    tone = _skin_tone(_ask(_SKIN_PROMPT, frame, 120))
    return f"{said} The person in front has {tone} skin." if tone else said


def denoise(look: str, strength: float) -> float:
    """How much of the frame FLUX redraws: the look's (subtle, balanced, strong) values."""
    low, middle, high = config.VIDEO_STUDIO_REDRAW_LOOKS[look]["denoise"]
    if strength <= 0.5:
        return low + (middle - low) * strength * 2
    return middle + (high - middle) * (strength - 0.5) * 2


def _local_median(lab: "np.ndarray", size: int) -> "np.ndarray":
    """The median Lab colour of the `size` x `size` square around each pixel."""
    import cv2
    import numpy as np

    scale, zero = np.float32([2.55, 1, 1]), np.float32([0, 128, 128])
    return (cv2.medianBlur(np.clip(lab * scale + zero, 0, 255).astype(np.uint8), size) - zero) / scale


def keep_colours(drawn: "np.ndarray", frame: "np.ndarray") -> "np.ndarray":
    """`drawn` in the colours of the frame it redraws, with no line stronger than the
    detail the frame has there. FLUX doesn't keep to either when only asked: it gave a
    speaker with dark brown skin a light one, and wrote on a blank wall (KI-173, KI-177).
    The medians ignore lines, eyes and a beard, so skin is compared with skin."""
    import cv2
    import numpy as np

    scale = max(drawn.shape[:2]) / 640
    lab, wanted = (cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
                   for image in (drawn, frame))
    around = 2 * round(20 * scale) + 1
    own = _local_median(lab, around)
    shift = filters.smooth_along(lab[..., 0] / 100, _local_median(wanted, around) - own, max(1, round(6 * scale)))
    # Black ink and hair stay black.
    shift[..., 0] = np.minimum(shift[..., 0], np.maximum(shift[..., 0], 0) * np.clip((lab[..., 0] - 10) / 25, 0, 1))
    # The lightest and darkest the frame gets near each pixel, its noise and faint marks aside.
    near = np.ones((2 * round(8 * scale) + 1,) * 2, np.uint8)
    soft = cv2.GaussianBlur(wanted, (0, 0), 1.2 * scale)
    low, high = cv2.erode(soft, near), cv2.dilate(soft, near)
    most = cv2.GaussianBlur(1.5 * np.maximum(0, (high - low).max(2) - 5), (0, 0), 4 * scale)[..., None]
    lab = np.clip(own + shift, low - 2, high + 2) + np.clip(lab - own, -most, most)
    return np.rint(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8)


def _grid(tiles: Sequence["np.ndarray"]) -> "np.ndarray":
    import numpy as np

    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


class Redrawer:
    """Redraws pictures of keyframes in one look. After one out-of-memory error it stays
    on the smaller FLUX file (Image Studio's fallback, design doc §4.3).

    `released` says whether the Model Manager has let FLUX go (Release VRAM). Drawing on
    would put it back on the card unseen, so the redraw stops there (KI-175)."""

    def __init__(self, look: str, strength: float, work_dir: Path,
                 released: Callable[[], bool] = lambda: False) -> None:
        self.look = config.VIDEO_STUDIO_REDRAW_LOOKS[look]
        self.denoise = denoise(look, strength)
        self.work_dir = Path(work_dir)
        self.unet = config.IMAGE_STUDIO_CN_Q5KS_UNET
        self.redrawn: Dict[int, "np.ndarray"] = {}
        self.released = released

    def draw(
        self, picture: Picture, frames: Sequence["np.ndarray"], description: str,
        on_step: Callable[[int], None],
    ) -> None:
        """Add `picture`'s new keyframes to `redrawn`. `frames` are the clip's frames at
        the working size."""
        import cv2
        import numpy as np

        self._stop_if_released()
        height, width = frames[0].shape[:2]
        source = _grid([frames[k] for k in picture.cells])
        start = _grid([self.redrawn[k] if k in picture.held else frames[k] for k in picture.cells])
        mask = np.full(source.shape, 255, np.uint8)
        mask[:height, :width * len(picture.held)] = 0  # the kept tiles are the top ones
        files = {}
        for title, image in (("Source Frames", source), ("Start Picture", start), ("Redraw Mask", mask)):
            path = self.work_dir / (title.lower().replace(" ", "_") + ".png")
            cv2.imwrite(str(path), image)
            files[f"title:{title}"] = path
        union_type, preprocessor = config.IMAGE_STUDIO_STYLE_STRUCTURE[self.look["structure"]]
        params = {
            "title:Positive Prompt": {"text": " ".join([self.look["prompt"], description]).strip()},
            "title:Flux Guidance": {"guidance": self.look["guidance"]},
            "title:Union Type": {"type": union_type},
            "title:Structure Preprocessor": {
                "preprocessor": preprocessor, "resolution": min(source.shape[:2])},
            "title:Apply ControlNet": {
                "strength": self.look["control"], "end_percent": self.look["control_end"]},
            "title:Sampler": {
                "seed": config.VIDEO_STUDIO_REDRAW_SEED, "steps": config.VIDEO_STUDIO_REDRAW_STEPS,
                "denoise": round(self.denoise, 3)},
        }

        def on_progress(event: comfy_driver.ProgressEvent) -> None:
            if event.prompt_id and self.released():
                comfy_driver.get_client().interrupt(event.prompt_id)
            if event.type == "progress" and event.node == SAMPLER_NODE:
                on_step(event.value)

        drawn = self._run(params, files, on_progress)
        if config.component_mode("comfy") != "real":
            drawn = _stand_in(start)
        if drawn is None or drawn.shape != source.shape:
            raise RedrawError("ComfyUI returned a picture of the wrong size.")
        for i, k in enumerate(picture.cells):
            if k in picture.new:
                y, x = i // 2 * height, i % 2 * width
                tile = drawn[y:y + height, x:x + width]
                self.redrawn.setdefault(k, keep_colours(tile, frames[k]))

    def _stop_if_released(self) -> None:
        job_context.check_cancelled()  # leaving the page releases FLUX too
        if self.released():
            raise RedrawError(RELEASED_MSG)

    def _run(self, params: dict, files: dict, on_progress) -> Optional["np.ndarray"]:
        import cv2
        import numpy as np

        while True:
            params["title:Load Diffusion Model"] = {"unet_name": self.unet}
            try:
                images = comfy_driver.run_workflow(
                    comfy_driver.load_workflow(RECIPE), params, input_images=files,
                    on_progress=on_progress, workflow_name="video_flux_keyframe")
                return cv2.imdecode(np.frombuffer(images[0].data, np.uint8), cv2.IMREAD_COLOR)
            except comfy_driver.ComfyExecutionError as exc:
                self._stop_if_released()
                if (not isinstance(exc, comfy_driver.ComfyOutOfMemoryError)
                        or self.unet == config.IMAGE_STUDIO_CN_Q4KM_UNET):
                    raise
                log.warning("redraw: %s ran out of memory -- freeing ComfyUI and going on with %s",
                            self.unet, config.IMAGE_STUDIO_CN_Q4KM_UNET)
                self.unet = config.IMAGE_STUDIO_CN_Q4KM_UNET
                comfy_driver.get_client().free_memory()


def _stand_in(start: "np.ndarray") -> "np.ndarray":
    """Mock mode's redrawn picture: the start picture in a few flat, warmer tones."""
    import cv2
    import numpy as np

    flat = (cv2.bilateralFilter(start, 5, 40, 5) // 40 * 40 + 20).astype(np.float32)
    return np.clip(flat * (0.9, 1.0, 1.1), 0, 255).astype(np.uint8)


# ===========================================================================
# 3. The frames between
# ===========================================================================


class _Flow:
    """Dense optical flow. flow(a, b)[y, x] is where a's pixel (x, y) went in b."""

    def __init__(self) -> None:
        import cv2

        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
        return self._dis.calc(a, b, None)


def _look_up(image: "np.ndarray", flow: "np.ndarray", smooth: bool = False) -> "np.ndarray":
    """`image` sampled at every pixel's own place plus `flow`."""
    import cv2
    import numpy as np

    height, width = flow.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    return cv2.remap(image, xs + flow[..., 0], ys + flow[..., 1],
                     cv2.INTER_CUBIC if smooth else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _gray(image: "np.ndarray") -> "np.ndarray":
    import cv2

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _trust(flow: _Flow, frame: "np.ndarray", key: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    """(the flow from `frame` to the keyframe `key`, how far to trust it at each pixel,
    0..1). A pixel counts if following the flow there and back returns to it, it lands
    inside the picture, and the two places look alike."""
    import cv2
    import numpy as np

    a, b = _gray(frame), _gray(key)
    there, back = flow(a, b), flow(b, a)
    miss = np.linalg.norm(there + _look_up(back, there), axis=2)
    limit = 0.8 + 0.06 * np.linalg.norm(there, axis=2)
    ok = np.exp(-(miss / limit) ** 2)
    unlike = np.abs(_look_up(key, there).astype(np.float32) - frame).mean(2)
    ok *= np.exp(-(cv2.GaussianBlur(unlike, (0, 0), 1.5) / 18.0) ** 2)
    height, width = a.shape
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = xs + there[..., 0], ys + there[..., 1]
    ok[(x < 0) | (y < 0) | (x > width - 1) | (y > height - 1)] = 0
    return there, cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 1.5)


def _meet(flow: _Flow, a: "np.ndarray", b: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    """What still separates two redrawn keyframes once both lie on the same frame (an eye
    drawn 4 px higher in one): the flow a->b and b->a, smoothed and kept short. Blending
    without it shows both eyes."""
    import cv2
    import numpy as np

    ga, gb = (cv2.GaussianBlur(_gray(x), (0, 0), 1.0) for x in (a, b))
    most = 0.03 * max(a.shape[:2])
    out = []
    for shift in (flow(ga, gb), flow(gb, ga)):
        shift = cv2.GaussianBlur(shift, (0, 0), 4.0)
        length = np.maximum(np.linalg.norm(shift, axis=2), 1e-3)
        out.append(shift * np.minimum(1.0, most / length)[..., None])
    return out[0], out[1]


def carry(
    frames: Sequence["np.ndarray"], redrawn: Dict[int, "np.ndarray"],
) -> Iterator["np.ndarray"]:
    """Every frame in the look: a keyframe as drawn, any other as its two neighbouring
    keyframes warped onto it and blended. A cut is never blended across, because every
    scene starts and ends with a keyframe."""
    import numpy as np

    flow, keys = _Flow(), sorted(redrawn)
    for i, frame in enumerate(frames):
        job_context.check_cancelled()
        if i in redrawn:
            yield redrawn[i]
            continue
        a, b = max(k for k in keys if k < i), min(k for k in keys if k > i)
        t = (i - a) / (b - a)
        (to_a, trust_a), (to_b, trust_b) = _trust(flow, frame, frames[a]), _trust(flow, frame, frames[b])
        ab, ba = _meet(flow, _look_up(redrawn[a], to_a), _look_up(redrawn[b], to_b))
        # One look-up through both steps: two in a row would blur the picture twice.
        shift_a, shift_b = t * ba, (1 - t) * ab
        on_a = _look_up(redrawn[a], shift_a + _look_up(to_a, shift_a), smooth=True).astype(np.float32)
        on_b = _look_up(redrawn[b], shift_b + _look_up(to_b, shift_b), smooth=True).astype(np.float32)
        weight_a, weight_b = (1 - t) * trust_a, t * trust_b
        total = weight_a + weight_b
        mix = (on_a * weight_a[..., None] + on_b * weight_b[..., None]) / np.maximum(total, 1e-4)[..., None]
        # Where neither flow can be trusted (something uncovered), the nearer keyframe.
        nearer = on_a if t <= 0.5 else on_b
        known = np.clip(total / 0.08, 0, 1)[..., None]
        yield np.clip(nearer + (mix - nearer) * known + 0.5, 0, 255).astype(np.uint8)
