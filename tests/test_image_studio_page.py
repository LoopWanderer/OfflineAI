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
const picture = (name, colour) => {
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = 4;
  const pen = canvas.getContext('2d'); pen.fillStyle = colour; pen.fillRect(0, 0, 4, 4);
  const bytes = atob(canvas.toDataURL('image/png').split(',')[1]);
  return new File([Uint8Array.from(bytes, (c) => c.charCodeAt(0))], name, { type: 'image/png' });
};
const zone = (slot) => document.querySelector(`[data-upload-slot="${slot}"]`);
const bag = (files) => { const data = new DataTransfer(); files.forEach((f) => data.items.add(f)); return data; };
const drop = async (slot, ...files) => {
  zone(slot).dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: bag(files) }));
  await later(200);
};
const choose = async (slot, ...files) => {
  const input = zone(slot).querySelector('input[type=file]');
  input.files = bag(files).files; input.dispatchEvent(new Event('change')); await later(200);
};
const names = (slot) => [...document.querySelectorAll(`[data-preview-slot="${slot}"] img`)].map((i) => i.alt);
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
          byId('generate-size').value = size; byId('generate-submit').disabled = false;
          click(byId('generate-submit')); await later(200);
        }
        return sent.map(([path, body]) => [path, body.mode, body.width, body.height]);
    """) == [["generate", "i2i", None, None], ["generate", "i2i", 832, 1216]]
