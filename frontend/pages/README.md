# pages/

One static HTML page per product (`text_hub.html`, `image_studio.html`,
`audio_studio.html`, `video_studio.html`, `atelier.html` + its per-sub-module
views, `knowledge_base.html`), each paired with its own JS. `dev_chat.html` is a
developer page, not a product: a bare streamed chat with the VLM for the
Phase 0 checks (`POST /api/dev/chat`, `docs/VERIFY_PHASE0.md`); the dashboard
doesn't link to it.

All six are built (Knowledge Base in Task 0.11, Text Hub in Phase 1, Image Studio
from Phase 2, Audio Studio in Phase 5, Atelier in Phase 6, Video Studio in Phase 7).

| Page | Its own scripts in `frontend/js/` |
|------|-----------------------------------|
| `text_hub.html` | `stream.js` (the reply word by word), `text_hub.js` |
| `image_studio.html` | `mask_brush.js` (painting a mask), `lookaround_viewer.js` with `vendor/three/` (the 360° tour), `image_studio.js` (every mode, Virtual Staging included) |
| `audio_studio.html` | `recorder.js` (the microphone), `audio_studio.js` |
| `video_studio.html` | `video_studio.js` (the tabs), `video_faceswap.js`, `video_upscale.js`, `video_style.js` |
| `atelier.html` | `recorder.js`, `atelier.js` (the cards and the switch), and `atelier_<module>.js` for each of the four |
| `knowledge_base.html` | `kb.js` |

Every page also loads `api.js` (the calls to the backend), `resource_meter.js` (the VRAM
and RAM bars), `release_vram.js` (the button) and `session_wipe.js` (leaving a page wipes its
session), and all but `dev_chat.html` `job_cancel.js` (the Cancel button of a job). The style
sheet is `frontend/css/style.css`. No framework, no build step, nothing from the internet.
