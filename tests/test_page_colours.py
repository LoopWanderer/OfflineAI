"""Every page's text can be read on its dark background (KI-181)."""

import pytest

PAGES = ["index.html"] + [f"pages/{name}.html" for name in (
    "text_hub", "image_studio", "audio_studio", "video_studio", "atelier", "knowledge_base", "dev_chat")]


@pytest.mark.parametrize("page", PAGES)
def test_no_text_is_black_on_the_dark_page(open_page, page):
    """Buttons, fields and lists have the browser's own black unless a style says otherwise.
    Parts that are hidden at first are looked at too; a light card may have black text."""
    black = open_page(page, """
        await later(500);
        const light = (el) => {
          for (; el; el = el.parentElement) {
            const part = getComputedStyle(el).backgroundColor.match(/[\\d.]+/g).map(Number);
            if (part.length === 3 || part[3] > 0.5) return part[0] + part[1] + part[2] > 380;
          }
          return false;
        };
        const ownText = (el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())
          || el.matches('input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=color]), select, textarea');
        return [...document.body.querySelectorAll('*:not(script):not(style):not(option)')]
          .filter((el) => el.id !== 'out' && ownText(el) && getComputedStyle(el).color === 'rgb(0, 0, 0)' && !light(el))
          .map((el) => `${el.tagName} #${el.id} .${el.className} ${el.textContent.trim().slice(0, 30)}`);
    """, answers="""
        const answer = (method, path) => path.includes('/products')
          ? [{ id: 'text_hub', name: 'Text Hub', description: 'Write' }] : {};
    """)
    assert black == []
