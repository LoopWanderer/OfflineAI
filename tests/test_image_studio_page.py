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


def test_a_new_photo_takes_the_place_of_the_old_one(page):
    """KI-231: a field for one photo ignored the second one, and the job ran on the first."""
    one, replaced, several = page("""
        const red = picture('red.png', 'red'), blue = picture('blue.png', 'blue');
        const single = [...document.querySelectorAll('[data-upload-slot][data-max-images="1"]')].map((z) => z.dataset.uploadSlot);
        const replaced = {};
        for (const slot of single) {
          await drop(slot, red); await drop(slot, blue); const dropped = names(slot).join();
          await choose(slot, red); replaced[slot] = [dropped, names(slot).join()];
        }
        await drop('generate-ref', red); await drop('generate-ref', blue);
        zone('generate-ref').dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: bag([picture('green.png', 'green')]) }));
        await later(300);
        return [single.length, replaced, names('generate-ref')];
    """)
    assert one == len(replaced) > 10
    assert set(map(tuple, replaced.values())) == {("blue.png", "red.png")}
    assert several == ["red.png", "blue.png"]  # a field for several is as it was


def test_the_job_and_the_brush_get_the_new_photo(page):
    said, sent, brush_follows = page("""
        const preview = () => document.querySelector('[data-preview-slot="edit-image"] img').src;
        await drop('edit-image', picture('red.png', 'red'));
        const brush = () => [...document.querySelectorAll('img.mask-brush-img')].map((i) => i.src);
        await until(() => brush().includes(preview()), 'the brush to show the photo');
        await drop('edit-image', picture('blue.png', 'blue'));
        await until(() => brush().includes(preview()), 'the brush to show the new photo');

        byId('generate-prompt').value = 'x'; subMode('i2i');
        await drop('generate-input', picture('red.png', 'red'));
        const red = document.querySelector('[data-preview-slot="generate-input"] img').src;
        const reading = drop('generate-input', picture('blue.png', 'blue'));
        click(byId('generate-submit')); await later(0);  // before the new one is read
        const said = byId('generate-error').textContent;
        await reading; await send('generate-submit');
        return [said, sent.map(([path, body]) => body.images[0] === red), true];
    """)
    assert said == "Upload at least one image for this sub-mode."  # not a job with the old photo
    assert sent == [False] and brush_follows


TRYON = """
for (const id of ['view-tryon', 'tryon-designer']) byId(id).hidden = false;
byId('tryon-designer').open = true;
const words = byId('tryon-description');
const type = (text) => { words.value = text; words.dispatchEvent(new Event('input', { bubbles: true })); };
const paint = async () => {
  const stage = byId('tryon-mask-stage');
  await until(() => stage.querySelector('canvas') && stage.querySelector('canvas').width > 1, 'the canvas to paint on');
  const canvas = stage.querySelector('canvas'), box = canvas.getBoundingClientRect();
  const at = (kind, x, y) => canvas.dispatchEvent(new PointerEvent(kind, { bubbles: true, pointerId: 1, button: 0, buttons: 1,
    clientX: box.left + x * box.width, clientY: box.top + y * box.height }));
  at('pointerdown', 0.4, 0.4); at('pointermove', 0.6, 0.6); at('pointerup', 0.6, 0.6);
};
"""

TRYON_SERVER = """
const sent = [];
let meta = {}, status = 'complete';
const answer = (method, path, body) => {
  if (method === 'POST' && path.startsWith('/api/image_studio/')) {
    sent.push([path.split('/image_studio/')[1], body]);
    return { id: 'j' + sent.length, status: 'running', images: [], meta: {} };
  }
  if (path.includes('/image_studio/job/')) {
    const red = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==';
    return { id: 'j', status, progress: 1, phase: 'x', error: '', images: [{ data_url: red, filename: 'a.png' }], meta };
  }
  return {};
};
"""


@pytest.fixture()
def tryon_page(open_page):
    return lambda script: open_page("pages/image_studio.html", HELPERS + TRYON + script, answers=TRYON_SERVER)


def test_the_words_of_a_designed_garment_go_with_it_to_the_try_on(tryon_page):
    """KI-248: the page dropped the user's own words and sent "the upper-body garment"."""
    assert tryon_page("""
        const seen = [];
        byId('tryon-design-prompt').value = 'a red striped cotton top';
        click(byId('tryon-design-submit'));
        const use = await until(() => [...document.querySelectorAll('#tryon-design-grid button')].find((b) => b.textContent === 'Use for try-on'), 'the design');
        byId('tryon-design-prompt').value = 'something else';  // typed since, for the next one
        click(use); seen.push(words.value);
        await drop('tryon-person', picture('p.png', 'grey', 60, 90)); await paint();
        await send('tryon-submit');
        seen.push(sent[sent.length - 1][0], sent[sent.length - 1][1].description);
        // Another garment: the words of the old one go, and the app reads the new one.
        await drop('tryon-garment', picture('g.png', 'blue', 30, 30)); seen.push(words.value);
        meta = { described_by: 'photo reader', garment_description: 'blue wool jumper' };
        await send('tryon-submit'); seen.push(sent[sent.length - 1][1].description);
        await until(() => words.value, 'the words of the photo reader'); seen.push(words.value);
        return seen;
    """) == ["a red striped cotton top", "tryon", "a red striped cotton top", "", "", "blue wool jumper"]


def test_words_about_one_garment_do_not_stay_for_the_next(tryon_page):
    """KI-256: "my red and white striped sailor shirt" still stood above the camel coat."""
    assert tryon_page("""
        const seen = [], look = () => seen.push(words.value);
        const takeAway = async () => {
          click(document.querySelector('[data-preview-slot="tryon-garment"] button'));
          await until(() => names('tryon-garment').length === 0, 'the empty slot');
        };
        type('my striped shirt');
        await drop('tryon-garment', picture('a.png', 'red', 30, 30)); look();      // the first picture
        await drop('tryon-garment', picture('a.png', 'red', 30, 30)); look();      // the same one again
        await drop('tryon-garment', picture('b.png', 'tan', 30, 40)); look();      // another one
        type('my camel coat'); await takeAway(); look();
        await drop('tryon-garment', picture('c.png', 'blue', 30, 30)); look();     // another one, in two steps
        await takeAway(); type('a blue jumper');                                   // typed for the next one
        await drop('tryon-garment', picture('d.png', 'blue', 40, 30)); look();
        return seen;
    """) == ["my striped shirt", "my striped shirt", "", "my camel coat", "", "a blue jumper"]


def test_what_the_user_wrote_about_the_garment_stays(tryon_page):
    assert tryon_page("""
        const seen = [];
        type('green silk blouse');
        await drop('tryon-garment', picture('b.png', 'green', 30, 40)); seen.push(words.value);
        await drop('tryon-person', picture('p.png', 'grey', 60, 90)); await paint();
        meta = { described_by: 'photo reader', garment_description: 'blue wool jumper' };
        await send('tryon-submit'); await later(900); seen.push(sent[0][1].description, words.value);
        // The app's own words, changed by the user, are the user's.
        type(''); await send('tryon-submit');
        await until(() => words.value === 'blue wool jumper', 'the words'); type('blue wool jumper with a hood');
        await send('tryon-submit'); await later(900); seen.push(words.value);
        return seen;
    """) == ["green silk blouse", "green silk blouse", "green silk blouse", "blue wool jumper with a hood"]


def test_the_page_says_so_when_the_garment_could_not_be_described(tryon_page):
    before, after, again, hint = tryon_page("""
        const note = () => byId('tryon-description-note').textContent.replace(/\\s+/g, ' ').trim();
        const seen = [note()];
        await drop('tryon-garment', picture('a.png', 'green', 30, 30));
        await drop('tryon-person', picture('p.png', 'grey', 60, 90)); await paint();
        meta = { described_by: 'nobody', garment_description: '' };
        await send('tryon-submit'); await until(() => note() !== seen[0], 'the note'); seen.push(note());
        await drop('tryon-garment', picture('b.png', 'red', 30, 30)); seen.push(note());
        return [...seen, byId('tryon-mask-hint').textContent];
    """)
    assert "describes the garment from its picture" in before and before == again
    assert after.startswith("The app couldn’t tell what the garment looks like.")
    assert hint.startswith("Paint over all of the old garment")


def test_the_page_says_when_the_sides_of_the_angles_were_not_painted_ahead(open_page):
    """KI-258: the angles are still made then, each with the strip it fills by itself."""
    server = """
    const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
    let widened = true;
    const done = (id, meta) => ({ id, status: 'complete', progress: 1, phase: 'x', meta,
      images: [{ index: 0, filename: 'a.png', mime: 'image/png', data_url: png }] });
    const answer = (method, path) => {
      if (method === 'POST') return { id: path.split('/').pop(), status: 'running', images: [], meta: {} };
      if (path.endsWith('/job/furnish')) return done('furnish', { staging: { seed: 1 } });
      if (path.endsWith('/job/multiview')) return done('multiview', { angles: [{ label: 'Pan left' }], widened });
      return {};
    };
    """
    said = open_page("pages/image_studio.html", HELPERS + """
        await drop('staging-image', picture('room.png', 'red', 400, 300));
        byId('staging-submit').disabled = false; click(byId('staging-submit'));
        await until(() => !byId('staging-multiview').hidden, 'the staged room');
        const angles = async () => {
          byId('staging-angles').hidden = true; click(byId('staging-angles-btn'));
          await until(() => !byId('staging-angles').hidden, 'the angles');
          return byId('staging-angles-caption').textContent;
        };
        const before = await angles(); widened = false;
        return [before, await angles()];
    """, answers=server)
    note = "The sides could not be painted ahead this time, so a view may show a strip along its edge."
    assert note not in said[0] and note in said[1]


def test_furnishing_says_what_helps_against_glassy_furniture(page):
    """KI-262, the owner's answer AC: a sentence at the slider, only where rooms are furnished; the default stays."""
    assert page("""
        for (let el = byId('staging-fidelity'); el; el = el.parentElement) el.hidden = false;
        const hint = [...document.querySelectorAll('.studio-hint')].find((p) => p.textContent.startsWith('Furniture looks like glass?'));
        const seen = ['furnish', 'restyle', 'exterior', 'furnish'].map((mode) => {
          click(document.querySelector(`#staging-mode-pills [data-value=${mode}]`));
          return [shown(hint), shown(byId('staging-fidelity'))];
        });
        return [hint.textContent, seen, byId('staging-fidelity').value];
    """) == ["Furniture looks like glass? Move this down, or stage the room again.",
             [[True, True], [False, True], [False, True], [True, True]], "0.85"]


def test_furnish_sends_what_is_brushed_to_keep(page):
    """KI-270, the owner's answer CG: the "Keep this" brush and its warning, only for Furnish."""
    seen = page("""
        for (let el = byId('staging-form'); el; el = el.parentElement) el.hidden = false;
        const pill = (mode) => click(document.querySelector(`#staging-mode-pills [data-value=${mode}]`));
        const warned = ['furnish', 'restyle', 'exterior', 'furnish'].map((mode) => { pill(mode); return shown(byId('keep-warning')); });
        await drop('staging-image', picture('room.png', 'red', 400, 300));
        byId('keep-details').open = true;
        await until(() => !byId('keep-mask-stage').hidden && byId('keep-mask-stage').querySelector('canvas').width === 400, 'the brush');
        const canvas = byId('keep-mask-stage').querySelector('canvas');
        const at = (fx, fy) => { const r = canvas.getBoundingClientRect();
          return { clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, pointerId: 1, bubbles: true }; };
        canvas.dispatchEvent(new PointerEvent('pointerdown', at(0.05, 0.9)));
        canvas.dispatchEvent(new PointerEvent('pointermove', at(0.2, 0.9)));
        canvas.dispatchEvent(new PointerEvent('pointerup', at(0.2, 0.9)));
        await send('staging-submit');
        const furnish = sent[sent.length - 1];
        const pixels = await new Promise((done) => { const img = new Image(); img.onload = () => {
          const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
          const pen = c.getContext('2d'); pen.drawImage(img, 0, 0);
          done([img.width, img.height, pen.getImageData(40, 270, 1, 1).data[0], pen.getImageData(360, 30, 1, 1).data[0]]); };
          img.src = furnish[1].keep; });
        pill('restyle'); await send('staging-submit'); const restyle = sent[sent.length - 1];
        pill('furnish'); click(byId('keep-mask-clear')); await send('staging-submit'); const cleared = sent[sent.length - 1];
        return { warned, text: byId('keep-warning').textContent, path: furnish[0], pixels,
                 restyle: [restyle[0], 'keep' in restyle[1]], cleared: 'keep' in cleared[1] };
    """)
    assert seen["warned"] == [True, False, False, True]
    assert "Fitted kitchen units, radiators" in seen["text"] and "painted anew" in seen["text"]
    assert seen["path"] == "staging/furnish" and seen["pixels"] == [400, 300, 255, 0]
    assert seen["restyle"] == ["staging/restyle", False] and seen["cleared"] is False
