# Vendored three.js (Image-to-3D turntable viewer)

These files are the **locally bundled** three.js the Image-to-3D mode
(`dev_phases/PHASE_4_IMAGE3D_RPPG.md` Task 4.1) uses to render the interactive
turntable **offline** — the design's hard rule: *"a LOCALLY BUNDLED three.js
file (no CDN — this must work offline)."* They are committed to the repo (not
fetched at runtime) so the app makes **zero network requests** to display a 3D
mesh, on the air-gapped production machine and everywhere else.

| File | Purpose |
|------|---------|
| `three.min.js` | three.js core (WebGL renderer, scene graph, cameras, lights) |
| `GLTFLoader.js` | loads the exported `.glb` mesh (registers `THREE.GLTFLoader`) |
| `OrbitControls.js` | orbit/zoom + the `autoRotate` turntable (registers `THREE.OrbitControls`) |

## Provenance

- **Library:** [three.js](https://threejs.org/) — MIT License (© three.js authors).
- **Version:** **r128** (`three@0.128.0`).
- **Build flavour:** the **UMD** build + the `examples/js/` **global-script**
  addons — i.e. plain `<script>` tags that attach `THREE`, `THREE.GLTFLoader`,
  and `THREE.OrbitControls` to `window`. No ES-module import maps, no bundler,
  no build step — the right shape for this project's no-build static frontend.
- **Source:** fetched from `https://unpkg.com/three@0.128.0/{build/three.min.js,
  examples/js/loaders/GLTFLoader.js, examples/js/controls/OrbitControls.js}`
  during development; committed verbatim.

## Why r128 (UMD globals) specifically

three.js dropped the `examples/js/` global-script addons around r137 (moving to
`examples/jsm/` ES modules only). r128 is a stable release that still ships the
`GLTFLoader` / `OrbitControls` as plain global scripts, which load with three
`<script>` tags and no import-map plumbing — the most robust option for a
no-build, file-served, **offline** page. A turntable viewer needs nothing newer.

## How it is loaded

`frontend/pages/image_studio.html` includes the three files (plus
`frontend/js/image3d_viewer.js`) with `defer` local `<script src="/js/vendor/
three/…">` tags. The viewer hands the `.glb` to `GLTFLoader.parse()` from an
**in-memory ArrayBuffer** (decoded from the job's base64 data URL), so even the
mesh asset is never fetched over the network. Phase 8 confirms the zero-network
load with the browser network panel offline (see `docs/DEFERRED_VERIFICATION.md`).
