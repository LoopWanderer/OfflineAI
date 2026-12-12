# Vendored three.js (Virtual Staging look-around viewer)

`three.min.js` is the **locally bundled** three.js that Virtual Staging's
look-around tour uses to show a room's 360° view **offline**
(`frontend/js/lookaround_viewer.js`). It is committed to the repo, not fetched
at runtime, so showing a tour makes **zero network requests**: on the
air-gapped production machine and everywhere else. An exported tour (one HTML
file) inlines this same file.

| File | Purpose |
|------|---------|
| `three.min.js` | three.js core (WebGL renderer, scene graph, cameras, textures) |

It was first added for Image-to-3D's turntable viewer (Task 4.1). That mode
was removed on 2026-12-12 (owner decision), and with it its viewer
(`image3d_viewer.js`) and the two addons only it used, `GLTFLoader.js` and
`OrbitControls.js`.

## Provenance

- **Library:** [three.js](https://threejs.org/) — MIT License (© three.js authors).
- **Version:** **r128** (`three@0.128.0`).
- **Build flavour:** the **UMD** build: a plain `<script>` tag that attaches
  `THREE` to `window`. No ES-module import maps, no bundler, no build step —
  the right shape for this project's no-build static frontend, and for
  inlining into an exported tour.
- **Source:** fetched from `https://unpkg.com/three@0.128.0/build/three.min.js`
  during development; committed verbatim.

## How it is loaded

`frontend/pages/image_studio.html` includes it with a `defer` local
`<script src="/js/vendor/three/three.min.js">` tag, followed by
`lookaround_viewer.js`. The tour's "Export" button fetches both files from the
app and inlines them into the downloaded HTML, so the exported tour opens with
no server and no network.
