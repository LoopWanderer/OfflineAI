/*
 * image3d_viewer.js -- the Image-to-3D turntable viewer (Task 4.1).
 *
 * `01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) -- single image -> mesh +
 * turntable (single objects)". This is the "turntable preview" the task asks
 * for, implemented as an INTERACTIVE three.js viewer that renders in the
 * browser's WebGL from a LOCALLY BUNDLED three.js (frontend/js/vendor/three/ --
 * three.js r128 UMD globals; NO CDN, NO build step), so it works fully OFFLINE.
 *
 * Why the in-browser viewer over a server-side pyrender orbit render (the two
 * options the task lets us choose between, "pick whichever is more robust on
 * Windows"): a headless server-side renderer (pyrender/OSMesa/EGL) is notoriously
 * fragile to install on Windows -- offscreen GL contexts there need OSMesa or an
 * EGL shim that the 16GB production box does not ship, and it would burn GPU/CPU
 * on the server for every turntable. The three.js viewer needs NO server GPU, NO
 * extra Python deps, NO ffmpeg frame assembly; it is the user's own browser
 * WebGL, so it is identical on Windows and everywhere else, it is genuinely
 * interactive (auto-rotate turntable + orbit/zoom by hand), and -- crucially --
 * it works OFFLINE from the bundled file. See docs/DEFERRED_VERIFICATION.md.
 *
 * The GLB is handed to GLTFLoader.parse() from an in-memory ArrayBuffer decoded
 * from the job's base64 data URL, so loading the mesh makes ZERO network
 * requests (the offline requirement -- verified in Phase 8).
 *
 * Graceful degradation: if three.js is missing or WebGL is unavailable, the
 * viewer shows a short message and the still poster (already rendered
 * server-side) + the download links still work.
 *
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  function base64ToArrayBuffer(dataUrl) {
    // Accept either a bare base64 string or a full `data:...;base64,XXXX` URL.
    var comma = dataUrl.indexOf(",");
    var b64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
    var binary = global.atob(b64);
    var len = binary.length;
    var bytes = new Uint8Array(len);
    for (var i = 0; i < len; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes.buffer;
  }

  function threeAvailable() {
    return (
      typeof global.THREE !== "undefined" &&
      global.THREE &&
      typeof global.THREE.WebGLRenderer === "function" &&
      typeof global.THREE.GLTFLoader === "function"
    );
  }

  /*
   * createTurntableViewer(options)
   *   options.container : the element to render into (a block element)
   *   options.glbDataUrl: the GLB as a base64 data URL (or bare base64)
   *   options.posterUrl : optional still poster shown until the GLB parses / on failure
   *   options.onError   : optional (message) => void
   * Returns a handle with `dispose()`; safe to call repeatedly (each call
   * tears down the previous viewer bound to the same container).
   */
  function createTurntableViewer(options) {
    var opts = options || {};
    var container = opts.container;
    if (!container) {
      return { dispose: function () {} };
    }

    // Tear down any previous viewer on this container.
    if (container._offlineAiViewer && container._offlineAiViewer.dispose) {
      container._offlineAiViewer.dispose();
    }
    container.innerHTML = "";

    function fail(message) {
      container.innerHTML = "";
      var wrap = document.createElement("div");
      wrap.className = "studio-3d-fallback";
      if (opts.posterUrl) {
        var poster = document.createElement("img");
        poster.className = "studio-3d-poster";
        poster.src = opts.posterUrl;
        poster.alt = "Rendered preview of the 3D model";
        wrap.appendChild(poster);
      }
      var note = document.createElement("p");
      note.className = "studio-note";
      note.textContent =
        message ||
        "Interactive 3D preview unavailable in this browser -- the still preview " +
          "is shown above; download the mesh to view it in any 3D tool.";
      wrap.appendChild(note);
      container.appendChild(wrap);
      if (opts.onError) {
        opts.onError(message);
      }
      return { dispose: function () {} };
    }

    if (!threeAvailable()) {
      return fail(
        "3D viewer library did not load (frontend/js/vendor/three/) -- showing the still preview."
      );
    }

    var THREE = global.THREE;
    var width = container.clientWidth || 480;
    var height = container.clientHeight || Math.round(width * 0.75);

    var renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch (err) {
      return fail("WebGL is not available in this browser -- showing the still preview.");
    }
    renderer.setPixelRatio(global.devicePixelRatio || 1);
    renderer.setSize(width, height, false);
    renderer.setClearColor(0x181a20, 1);
    container.appendChild(renderer.domElement);
    renderer.domElement.className = "studio-3d-canvas";

    var scene = new THREE.Scene();
    var camera = new THREE.PerspectiveCamera(45, width / height, 0.01, 100);
    camera.position.set(0, 0.6, 3);

    // Lighting: a hemisphere fill + a key directional so the mesh reads in 3D
    // even without materials/normals baked into the GLB.
    scene.add(new THREE.HemisphereLight(0xffffff, 0x40444c, 1.1));
    var key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(2, 3, 2);
    scene.add(key);
    var rim = new THREE.DirectionalLight(0xffffff, 0.4);
    rim.position.set(-2, 1, -2);
    scene.add(rim);

    var controls = null;
    if (typeof THREE.OrbitControls === "function") {
      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.autoRotate = true; // the turntable
      controls.autoRotateSpeed = 2.2;
      controls.enablePan = false;
    }

    var root = new THREE.Group();
    scene.add(root);
    var disposed = false;
    var rafId = null;

    function frameObject(object) {
      // Center + scale the loaded model to a unit-ish size and aim the camera.
      var box = new THREE.Box3().setFromObject(object);
      var size = new THREE.Vector3();
      var center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      object.position.sub(center); // recenter at origin
      var maxDim = Math.max(size.x, size.y, size.z) || 1;
      var scale = 1.6 / maxDim;
      object.scale.setScalar(scale);
      var dist = 3.0;
      camera.position.set(0, 0.5, dist);
      camera.lookAt(0, 0, 0);
      if (controls) {
        controls.target.set(0, 0, 0);
        controls.update();
      }
    }

    try {
      var loader = new THREE.GLTFLoader();
      var buffer = base64ToArrayBuffer(opts.glbDataUrl || "");
      // parse() reads the in-memory ArrayBuffer -- ZERO network requests.
      loader.parse(
        buffer,
        "",
        function (gltf) {
          if (disposed) {
            return;
          }
          root.add(gltf.scene);
          frameObject(gltf.scene);
        },
        function (err) {
          fail("Could not parse the 3D mesh: " + (err && err.message ? err.message : err));
        }
      );
    } catch (err) {
      return fail("Could not load the 3D mesh: " + (err && err.message ? err.message : err));
    }

    function animate() {
      if (disposed) {
        return;
      }
      rafId = global.requestAnimationFrame(animate);
      if (controls) {
        controls.update();
      } else {
        root.rotation.y += 0.01; // fallback turntable if OrbitControls is absent
      }
      renderer.render(scene, camera);
    }
    animate();

    function onResize() {
      if (disposed) {
        return;
      }
      var w = container.clientWidth || width;
      var h = container.clientHeight || Math.round(w * 0.75);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
    global.addEventListener("resize", onResize);

    var handle = {
      dispose: function () {
        if (disposed) {
          return;
        }
        disposed = true;
        if (rafId) {
          global.cancelAnimationFrame(rafId);
        }
        global.removeEventListener("resize", onResize);
        if (controls && controls.dispose) {
          controls.dispose();
        }
        scene.traverse(function (obj) {
          if (obj.geometry && obj.geometry.dispose) {
            obj.geometry.dispose();
          }
          if (obj.material) {
            var mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            mats.forEach(function (m) {
              if (m && m.dispose) {
                m.dispose();
              }
            });
          }
        });
        if (renderer.dispose) {
          renderer.dispose();
        }
        if (renderer.domElement && renderer.domElement.parentNode === container) {
          container.removeChild(renderer.domElement);
        }
        if (container._offlineAiViewer === handle) {
          container._offlineAiViewer = null;
        }
      },
    };
    container._offlineAiViewer = handle;
    return handle;
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.createTurntableViewer = createTurntableViewer;
})(window);
