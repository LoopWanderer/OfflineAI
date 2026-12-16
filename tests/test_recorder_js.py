"""The microphone recorder widget (`frontend/js/recorder.js`) in a real browser, with a
stand-in microphone: which recordings get staged, and that the microphone is closed."""

from __future__ import annotations

import pytest

# A microphone and a MediaRecorder that behave like the browser's: `stop()` returns at
# once, and the data and the "stop" event follow later. The test page runs on a clock
# that skips ahead and doesn't wait for a real FileReader, so that is a stand-in too.
# Where it is used, `later(ms)` has to be there.
MICROPHONE = """
const mics = [];
let askMs = 0;
Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: {
  getUserMedia: async () => {
    await later(askMs);
    const mic = { live: true };
    mics.push(mic);
    return { getTracks: () => [{ stop: () => { mic.live = false; } }] };
  },
}});
let recordings = 0;
window.MediaRecorder = class extends EventTarget {
  constructor() { super(); this.state = 'inactive'; this.mimeType = 'audio/webm'; this.name = 'take ' + (++recordings); }
  start() { this.state = 'recording'; }
  stop() {
    this.state = 'inactive';
    setTimeout(() => {
      const data = new Event('dataavailable');
      data.data = new Blob([this.name]);
      this.dispatchEvent(data);
      this.dispatchEvent(new Event('stop'));
    }, 20);
  }
};
window.Blob = class {
  constructor(parts, options) { this.text = parts.map((p) => p.text || p).join(''); this.size = this.text.length; this.type = (options || {}).type; }
};
window.FileReader = class {
  readAsDataURL(blob) {
    setTimeout(() => { this.result = 'data:' + blob.type + ';base64,' + btoa(blob.text); this.onload(); }, 10);
  }
};
"""

STAND_INS = """
const later = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
""" + MICROPHONE + """
const staged = [];
const box = document.getElementById('box');
const rec = OfflineAI.createAudioRecorder({ container: box, onChange: (clip) => staged.push(atob(clip.dataUrl.split(',')[1])) });
const record = box.querySelector('.recorder-btn');
const again = box.querySelector('.recorder-rerecord');
const preview = box.querySelector('.recorder-preview');
const state = () => ({ staged, clip: rec.getClip() && atob(rec.getClip().dataUrl.split(',')[1]),
  shown: !preview.hidden, live: mics.filter((m) => m.live).length, button: record.textContent,
  error: box.querySelector('.recorder-error').textContent });
"""


@pytest.fixture()
def recorder(in_browser):
    return lambda script: in_browser(
        STAND_INS + script, files=["recorder.js"], body="<div id='box'></div>")


def test_a_recording_is_staged_when_it_is_stopped(recorder):
    assert recorder("""
        record.click(); await later(50);
        const during = state();
        record.click(); await later(200);
        return [during.live, during.button, state()];
    """) == [1, "Stop", {"staged": ["take 1"], "clip": "take 1", "shown": True, "live": 0,
                         "button": "Record", "error": ""}]


def test_a_recording_thrown_away_is_not_staged(recorder):
    """KI-054: "Re-record" while recording stops it, and the clip came back a moment later."""
    assert recorder("""
        record.click(); await later(50);
        again.click(); await later(200);
        return state();
    """) == {"staged": [], "clip": None, "shown": False, "live": 0, "button": "Record", "error": ""}


def test_a_thrown_away_recording_leaves_the_next_one_alone(recorder):
    assert recorder("""
        record.click(); await later(50);
        rec.reset(); record.click(); await later(100);  // the first one's "stop" arrives now
        const during = state();
        record.click(); await later(200);
        return [during.live, during.button, state().staged, state().clip];
    """) == [1, "Stop", ["take 2"], "take 2"]


def test_a_clip_thrown_away_while_it_is_read_is_not_staged(recorder):
    assert recorder("""
        record.click(); await later(50);
        record.click(); await later(25);  // its "stop" event has come, the clip is being read
        rec.reset(); await later(200);
        return state();
    """) == {"staged": [], "clip": None, "shown": False, "live": 0, "button": "Record", "error": ""}


def test_leaving_the_tab_keeps_what_was_recorded(recorder):
    result = recorder("""
        record.click(); await later(50);
        rec.stopStream(); await later(200);
        return state();
    """)
    assert result["clip"] == "take 1" and result["live"] == 0


@pytest.mark.parametrize("leave", ["rec.reset()", "rec.stopStream()"])
def test_a_microphone_allowed_too_late_is_closed_again(recorder, leave):
    assert recorder("""
        askMs = 100;
        record.click(); await later(10);
        %s; await later(300);
        return state();
    """ % leave) == {"staged": [], "clip": None, "shown": False, "live": 0, "button": "Record", "error": ""}
