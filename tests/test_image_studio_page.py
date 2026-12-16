"""Image Studio's page in a real browser."""

from __future__ import annotations

import pytest

SERVER = """
const sent = [];
const answer = (method, path, body) => {
  if (method === 'POST' && path.startsWith('/api/image_studio/')) {
    sent.push([path.split('/image_studio/')[1], body]);
    return { id: 'j1', status: 'running', images: [], meta: {} };
  }
  if (path.includes('/image_studio/job/')) return { id: 'j1', status: 'running', progress: 0, phase: 'x', images: [], meta: {} };
  return {};
};
"""

HELPERS = """
const click = (el) => el.click();
const picture = (name, colour, width = 4, height = 4) => {
  const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height;
  const pen = canvas.getContext('2d'); pen.fillStyle = colour; pen.fillRect(0, 0, width, height);
  const bytes = atob(canvas.toDataURL('image/png').split(',')[1]);
  return new File([Uint8Array.from(bytes, (c) => c.charCodeAt(0))], name, { type: 'image/png' });
};
const zone = (slot) => document.querySelector(`[data-upload-slot="${slot}"]`);
const bag = (files) => { const data = new DataTransfer(); files.forEach((f) => data.items.add(f)); return data; };
const names = (slot) => [...document.querySelectorAll(`[data-preview-slot="${slot}"] img`)].map((i) => i.alt);
const arrived = (slot, files) => until(() => names(slot).includes(files[files.length - 1].name), 'the preview in ' + slot);
const drop = (slot, ...files) => {
  zone(slot).dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: bag(files) }));
  return arrived(slot, files);
};
const choose = (slot, ...files) => {
  const input = zone(slot).querySelector('input[type=file]');
  input.files = bag(files).files; input.dispatchEvent(new Event('change'));
  return arrived(slot, files);
};
// Press a form's button and wait until its request is there.
const send = async (id) => {
  const before = sent.length; byId(id).disabled = false; click(byId(id));
  await until(() => sent.length > before, 'the request of ' + id);
};
const subMode = (value) => click(document.querySelector(`#generate-submode-pills [data-value=${value}]`));
"""


@pytest.fixture()
def page(open_page):
    return lambda script: open_page("pages/image_studio.html", HELPERS + script, answers=SERVER)


def test_image_to_image_starts_with_the_photos_own_size(page):
    """KI-226: the form sent a square unless the user changed it."""
    assert page("""
        const size = byId('generate-size'), seen = [];
        const look = () => seen.push([size.options[size.selectedIndex].text, size.options.length]);
        look(); subMode('i2i'); look();
        size.value = '1216x832'; subMode('reference'); look();
        size.value = '768x1344'; subMode('i2i'); look(); subMode('t2i'); look();
        return seen;
    """) == [["Square (1024×1024)", 5], ["Same as your photo", 6], ["Square (1024×1024)", 5],
             ["Landscape (1216×832)", 6], ["Tall 9:16 (768×1344)", 5]]


def test_the_photos_own_size_is_left_to_the_server(page):
    assert page("""
        byId('generate-prompt').value = 'x';
        subMode('i2i'); await drop('generate-input', picture('a.png', 'red'));
        for (const size of ['photo', '832x1216']) {
          byId('generate-size').value = size; await send('generate-submit');
        }
        return sent.map(([path, body]) => [path, body.mode, body.width, body.height]);
    """) == [["generate", "i2i", None, None], ["generate", "i2i", 832, 1216]]


def test_a_panorama_has_no_staging_choice(page):
    """KI-230: "Stage it: Furnish" on a panorama gave a room nobody could use."""
    assert page("""
        for (let el = byId('staging-tour'); el; el = el.parentElement) el.hidden = false;
        const choice = (there) => until(() => shown(byId('tour-stage-field')) === there
          && shown(byId('tour-panorama-note')) !== there, 'the staging choice to be ' + (there ? 'there' : 'gone'));
        const kind = (value) => { byId('tour-kind').value = value; byId('tour-kind').dispatchEvent(new Event('change')); };
        await choice(true); byId('tour-stage').value = 'furnish';
        await drop('tour-image', picture('strip.png', 'red', 480, 100)); await choice(false);
        await send('tour-submit');
        kind('photo'); await choice(true); await send('tour-submit');
        kind('auto'); await choice(false);
        click(document.querySelector('[data-preview-slot="tour-image"] button')); await choice(true);
        await drop('tour-image', picture('room.png', 'blue', 400, 300)); await send('tour-submit');
        kind('panorama'); await choice(false);
        return [byId('tour-panorama-note').textContent.replace(/\\s+/g, ' ').trim(),
                sent.map(([path, body]) => [path, body.kind, body.stage])];
    """) == ["A panorama can\u2019t be staged. Stage a normal photo of the room first, then make the tour from it.",
             [["staging/lookaround", "auto", "none"], ["staging/lookaround", "photo", "furnish"],
              ["staging/lookaround", "auto", "furnish"]]]


def test_a_click_before_the_photo_is_read_gets_a_message(page):
    assert page("""
        byId('generate-prompt').value = 'x'; subMode('i2i');
        const reading = drop('generate-input', picture('a.png', 'red'));
        click(byId('generate-submit')); await later(0);
        const said = shown(byId('generate-error')) && byId('generate-error').textContent;
        await reading; await send('generate-submit');
        return [said, shown(byId('generate-error')), sent.length];
    """) == ["Upload at least one image for this sub-mode.", False, 1]
