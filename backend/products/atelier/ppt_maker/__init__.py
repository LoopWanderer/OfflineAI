"""PPT Maker -- VLM -> schema-enforced slide JSON -> python-pptx -> editable
.pptx (+ PDF), with optional Flux slide images (Task 6.3).

`01_PROJECT_DESIGN.md` §7.2 item 5 + `dev_phases/PHASE_6_ATELIER.md` Task 6.3.
This package's `service.router` is aggregated under `/api/atelier/ppt_maker/...`
by `backend/products/atelier/__init__.py`. Modules:

  * ``outline``       -- the deck schema + validation + auto-retry authoring
                         (VLM, KB-grounded source notes), mock/real split.
  * ``render_pptx``   -- python-pptx rendering (2-3 built-in themes, speaker
                         notes) + LibreOffice-headless PDF export (capability-
                         gated; documented pptx-only fallback).
  * ``slide_images``  -- optional Flux T2I images for image-prompt slides
                         (batch then release, per the Model Manager).
  * ``jobs``          -- the background-job object shared by outline/images/render.
  * ``service``       -- the FastAPI router (the module-view flow).
"""
