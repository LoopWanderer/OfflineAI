"""A video face swap shows one named bar per pass (KI-154).

The owner's decision I (2026-12-15): "a video face swap shows one named bar per
pass, e.g. 'Analysing faces 40/165', 'Swapping faces 40/165', 'Restoring faces
40/165'. The ETA restarts with each pass. Name the passes from the recipe's nodes
in reactor_video_faceswap.json, not from the order of ComfyUI's progress events."

On machine 3 (DV-293) ComfyUI sent five bars for one swap: loading the frames,
ReActor's unsafe-content check, its face analysis, the swap and the restore. The
page read each as "Swapping frame N/M", the bar filled five times, and the ETA
counted from the first pass (15 % and 6,067 s left with about 7 min to go).
"""

from __future__ import annotations

import pytest

from backend import comfy_driver
from backend.products.video_studio import faceswap, jobs

FRAMES = 165


def _recipe_node(kind: str) -> str:
    (node,) = [n for n, k in faceswap.recipe_node_types().items() if k == kind]
    return node


def test_every_node_of_the_recipe_that_runs_a_pass_has_names():
    kinds = set(faceswap.recipe_node_types().values())
    assert {"VHS_LoadVideo", "ReActorFaceSwap", "ReActorRestoreFace", "VHS_VideoCombine"} <= kinds
    for kind in kinds - {"LoadImage"}:  # the source face is one picture: no bar
        assert kind in faceswap.FACESWAP_PASSES, kind
    assert faceswap.FACESWAP_PASSES["ReActorFaceSwap"] == (
        "Checking frames", "Analysing faces", "Swapping faces")


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _progress(node, value, total=FRAMES):
    return comfy_driver.ProgressEvent(type="progress", node=node, value=value, max=total,
                                      fraction=value / total)


def _five_pass_stream():
    """(event, seconds a frame takes) as machine 3's swap sent them, with each
    pass's own speed (ReActor on the CPU: the analysis ~5.8 s a frame, the swap
    ~2.7 s)."""
    load, swap, restore = (_recipe_node(k) for k in
                           ("VHS_LoadVideo", "ReActorFaceSwap", "ReActorRestoreFace"))
    stream = [(comfy_driver.ProgressEvent(type="start"), 0.0)]
    for node, speed, resets in [(load, 0.006, False), (swap, 0.27, True), (swap, 5.8, True),
                                (swap, 2.7, True), (restore, 0.5, True)]:
        stream += [(_progress(node, i), speed) for i in range(1, FRAMES + 1)]
        if resets:
            stream.append((_progress(node, 0), 0.0))
    stream.append((comfy_driver.ProgressEvent(type="executed", node=_recipe_node("VHS_VideoCombine")), 0.0))
    return stream


def _run(stream):
    clock = Clock()
    job = jobs.new_job("faceswap", clock=clock)
    passes = faceswap.PassTracker(faceswap.recipe_node_types())
    seen = []
    for event, speed in stream:
        clock.t += speed
        faceswap._apply_progress(job, event, passes)
        seen.append(job.to_public())
    return seen


def test_five_passes_show_one_named_bar_each():
    seen = _run(_five_pass_stream())
    phases = [s["phase"] for s in seen]
    for name in ("Loading frames", "Checking frames", "Analysing faces", "Swapping faces",
                 "Restoring faces"):
        at_40 = phases.index(f"{name} 40/{FRAMES}")
        assert seen[at_40]["progress"] == pytest.approx(40 / FRAMES, abs=1e-4)  # this pass's bar
        assert phases.index(f"{name} {FRAMES}/{FRAMES}") > at_40
    names_in_order = []
    for phase in phases:
        name = phase.rsplit(" ", 1)[0]
        if "/" in phase and (not names_in_order or names_in_order[-1] != name):
            names_in_order.append(name)
    assert names_in_order == ["Loading frames", "Checking frames", "Analysing faces",
                              "Swapping faces", "Restoring faces"]
    assert seen[-1]["phase"] == "Reassembling the clip & keeping the audio…"
    assert "Swapping frame" not in " ".join(phases)  # the old one-name-fits-all phase


def test_the_eta_restarts_with_each_pass():
    seen = _run(_five_pass_stream())
    by_phase = {s["phase"]: s for s in seen}
    # The ETA of each pass comes from that pass's own speed: frames left x its rate.
    for name, speed in [("Checking frames", 0.27), ("Analysing faces", 5.8),
                        ("Swapping faces", 2.7), ("Restoring faces", 0.5)]:
        snap = by_phase[f"{name} 40/{FRAMES}"]
        assert snap["eta_seconds"] == pytest.approx(speed * (FRAMES - 40), rel=0.01), name
        assert by_phase[f"{name} 1/{FRAMES}"]["eta_seconds"] is None  # not measured yet
    # The old count from the first pass: at the swap's frame 40 it would have said
    # elapsed-since-the-start / 40 x 125, about 3,500 s for 340 s of work left.
    swap_40 = by_phase[f"Swapping faces 40/{FRAMES}"]
    assert swap_40["eta_seconds"] < 400
    assert swap_40["elapsed_seconds"] > 1000  # the elapsed time still counts from the start


def test_the_names_come_from_the_node_not_from_the_order():
    # Another numbering, no load pass, and the restore before anything else: each
    # pass is still named by the node that sends it.
    passes = faceswap.PassTracker({"7": "ReActorRestoreFace", "9": "ReActorFaceSwap",
                                   "3": "SomeNewNode"})
    names = []
    for node, values in [("7", [1, 2, 0]), ("9", [1, 2, 0, 1, 2, 0, 1, 2, 0]), ("3", [1, 2])]:
        for value in values:
            name, new = passes.advance(node, value)
            if new:
                names.append(name)
    assert names == ["Restoring faces", "Checking frames", "Analysing faces", "Swapping faces",
                     "Working on the frames"]


def test_a_bar_that_restarts_without_a_reset_is_a_new_pass():
    passes = faceswap.PassTracker({"60": "ReActorFaceSwap"})
    assert passes.advance("60", 1) == ("Checking frames", True)
    assert passes.advance("60", 5) == ("Checking frames", False)
    assert passes.advance("60", 5) == ("Checking frames", False)  # a repeated count: same pass
    assert passes.advance("60", 1) == ("Analysing faces", True)   # the count dropped


@pytest.mark.parametrize("restore, passes", [(True, 5), (False, 4)])
def test_the_mock_sends_the_recipes_passes(restore, passes):
    events = []
    faceswap._emit_mock_frames(3, events.append, restore=restore)
    bars = [e for e in events if e.type == "progress" and e.value == 1]
    assert len(bars) == passes
    tracker = faceswap.PassTracker(faceswap.recipe_node_types())
    names = [name for e in events if e.type == "progress"
             for name, new in [tracker.advance(e.node, e.value)] if new]
    expected = ["Loading frames", "Checking frames", "Analysing faces", "Swapping faces"]
    assert names == expected + (["Restoring faces"] if restore else [])
    assert events[-1].type == "executed" and events[-1].node == _recipe_node("VHS_VideoCombine")
