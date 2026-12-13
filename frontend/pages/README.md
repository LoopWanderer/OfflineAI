# pages/

One static HTML page per product (`text_hub.html`, `image_studio.html`,
`audio_studio.html`, `video_studio.html`, `atelier.html` + its per-sub-module
views, `knowledge_base.html`), each paired with its own JS. `dev_chat.html` is a
developer page, not a product: a bare streamed chat with the VLM for the
Phase 0 checks (`POST /api/dev/chat`, `docs/VERIFY_PHASE0.md`); the dashboard
doesn't link to it.

Task 0.2 (`dev_phases/PHASE_0_FOUNDATION.md`) added a stub for each of the
six so the dashboard tiles have somewhere to navigate to -- topbar +
"back to dashboard" link, no feature logic. Each product replaces its stub
with the real page as it's built (Text Hub in Phase 1, Image Studio from
Phase 2, Audio Studio in Phase 5, Atelier in Phase 6, Video Studio in
Phase 7, Knowledge Base in Task 0.11).
