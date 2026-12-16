/**
 * lookaround_viewer.js -- a Street-View-style 360 viewer for the Virtual
 * Staging look-around tour (2026-12-08).
 *
 * Each room is one equirectangular (2:1) image wrapped on the inside of a
 * sphere with the bundled three.js (r128, no CDN). Drag to look around, scroll
 * or pinch to zoom, arrow keys work too. Arrows ("links") jump to other rooms.
 *
 * Self-contained on purpose: the SAME file runs in Image Studio (with the
 * tour editor in image_studio.js on top) and inside an exported tour, a single
 * offline HTML file with three.js and this file inlined. It depends only on
 * `THREE` (and falls back to a flat image if WebGL is unavailable).
 *
 * Angles: yaw 0 is the centre of the room's image (straight ahead in the
 * source photo), positive yaw turns right; pitch is up/down, both in degrees.
 * Tour data: { title, start, rooms: [{ id, name, image, startYaw, links:
 * [{ to, yaw, pitch }] }] }.
 *
 * API (window.OfflineAI.LookAround):
 *   createViewer(container, { onRoomChange }) -> viewer
 *     viewer.setTour(tour) / showRoom(id, yaw) / getView() / setView(yaw, pitch)
 *     viewer.currentRoomId() / refresh() / destroy()
 *   mountTour(container, tour)      -- the read-only player (exported tours)
 *   buildExportHtml(tour, threeSource, viewerSource) -> a complete HTML page
 */
(function (global) {
  "use strict";

  const DEG = Math.PI / 180;
  const MIN_FOV = 30;
  const MAX_FOV = 100;
  // What the AI paints straight up and down is twisted, so the view stops before it (KI-229).
  // At 60° its tip still showed in three of four rooms (the owner's answer W). Exported
  // tours carry this file, so they stop here too.
  const MAX_PITCH = 52;

  const STYLE = `
.la-viewer { position: relative; width: 100%; height: 100%; min-height: 260px; overflow: hidden;
  background: #0b0d12; border-radius: 10px; cursor: grab; touch-action: none; user-select: none;
  outline: none; }
.la-viewer.is-dragging { cursor: grabbing; }
.la-viewer canvas { position: absolute; inset: 0; display: block; width: 100% !important;
  height: 100% !important; }
.la-viewer .la-flat { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
  display: block; }
.la-viewer .la-layer { position: absolute; inset: 0; pointer-events: none; }
.la-viewer .la-hotspot { position: absolute; transform: translate(-50%, -50%); pointer-events: auto;
  display: flex; flex-direction: column; align-items: center; gap: 4px; background: none; border: 0;
  color: #fff; cursor: pointer; font: 600 13px/1.2 system-ui, sans-serif; }
.la-viewer .la-hotspot-arrow { width: 46px; height: 46px; border-radius: 50%; display: grid;
  place-items: center; background: rgba(255,255,255,0.88); color: #1b2230; font-size: 24px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.45); transition: transform 0.15s ease; }
.la-viewer .la-hotspot:hover .la-hotspot-arrow, .la-viewer .la-hotspot:focus .la-hotspot-arrow {
  transform: scale(1.12); }
.la-viewer .la-hotspot-label { padding: 2px 8px; border-radius: 6px; background: rgba(0,0,0,0.6);
  white-space: nowrap; }
.la-viewer .la-title { position: absolute; left: 12px; top: 10px; padding: 4px 10px; border-radius: 6px;
  background: rgba(0,0,0,0.55); color: #fff; font: 600 14px/1.3 system-ui, sans-serif;
  pointer-events: none; }
.la-viewer .la-fade { position: absolute; inset: 0; background: #000; opacity: 0;
  transition: opacity 0.22s ease; pointer-events: none; }
.la-viewer .la-fade.is-on { opacity: 1; }
.la-viewer .la-flat-links { position: absolute; left: 0; right: 0; bottom: 10px; display: flex;
  justify-content: center; gap: 8px; flex-wrap: wrap; pointer-events: auto; }
.la-viewer .la-flat-links button { padding: 6px 12px; border-radius: 6px; border: 0; cursor: pointer; }
.la-viewer .la-note { position: absolute; right: 10px; bottom: 8px; color: #cfd6e4;
  font: 12px/1.3 system-ui, sans-serif; background: rgba(0,0,0,0.45); padding: 2px 8px;
  border-radius: 6px; pointer-events: none; }
`;

  function injectStyle() {
    if (document.getElementById("la-style")) {
      return;
    }
    const style = document.createElement("style");
    style.id = "la-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function wrapYaw(yaw) {
    let y = ((yaw + 180) % 360 + 360) % 360 - 180;
    if (y === -180) {
      y = 180;
    }
    return y;
  }

  // Direction for (yaw, pitch) in the sphere's frame (see the file header;
  // the sphere is mirrored so the image is not reversed from the inside).
  function direction(yaw, pitch) {
    const y = yaw * DEG;
    const p = pitch * DEG;
    return [-Math.cos(p) * Math.cos(y), Math.sin(p), -Math.cos(p) * Math.sin(y)];
  }

  function webglAvailable() {
    try {
      const canvas = document.createElement("canvas");
      return !!(global.WebGLRenderingContext && (canvas.getContext("webgl2") || canvas.getContext("webgl")));
    } catch (err) {
      return false;
    }
  }

  function createViewer(container, options) {
    injectStyle();
    const opts = options || {};
    container.classList.add("la-viewer");
    container.tabIndex = 0;
    container.innerHTML = "";

    const layer = document.createElement("div");
    layer.className = "la-layer";
    const title = document.createElement("div");
    title.className = "la-title";
    title.hidden = true;
    const fade = document.createElement("div");
    fade.className = "la-fade";

    let tour = { rooms: [] };
    let roomId = null;
    let yaw = 0;
    let pitch = 0;
    let fov = 75;
    let three = null;   // { renderer, scene, camera, mesh }
    let flatImg = null;
    const textures = new Map();
    let destroyed = false;
    let resizeObserver = null;

    const use3d = !!global.THREE && webglAvailable();
    if (use3d) {
      try {
        const THREE = global.THREE;
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, 2));
        renderer.outputEncoding = THREE.sRGBEncoding;
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(fov, 1, 0.1, 1100);
        const geometry = new THREE.SphereGeometry(500, 64, 40);
        geometry.scale(-1, 1, 1);
        const material = new THREE.MeshBasicMaterial({ color: 0x222222 });
        const mesh = new THREE.Mesh(geometry, material);
        scene.add(mesh);
        container.appendChild(renderer.domElement);
        three = { THREE, renderer, scene, camera, mesh, material };
      } catch (err) {
        three = null;
      }
    }
    if (!three) {
      flatImg = document.createElement("img");
      flatImg.className = "la-flat";
      flatImg.alt = "360 view (flat: this browser has no WebGL)";
      container.appendChild(flatImg);
      const note = document.createElement("div");
      note.className = "la-note";
      note.textContent = "Flat preview: this browser has no WebGL for the 360 view.";
      container.appendChild(note);
    }
    container.appendChild(layer);
    container.appendChild(title);
    container.appendChild(fade);

    function room(id) {
      return (tour.rooms || []).find((r) => r.id === id) || null;
    }

    function size() {
      const width = container.clientWidth || 640;
      const height = container.clientHeight || 360;
      return [width, height];
    }

    function renderHotspots() {
      layer.innerHTML = "";
      const current = room(roomId);
      if (!current) {
        return;
      }
      const links = (current.links || []).filter((link) => room(link.to));
      if (!three) {
        const row = document.createElement("div");
        row.className = "la-flat-links";
        links.forEach((link) => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = "→ " + room(link.to).name;
          button.addEventListener("click", () => follow(link));
          row.appendChild(button);
        });
        layer.appendChild(row);
        return;
      }
      const [width, height] = size();
      const camera = three.camera;
      const forward = direction(yaw, pitch);
      links.forEach((link) => {
        const d = direction(link.yaw, link.pitch == null ? -20 : link.pitch);
        if (d[0] * forward[0] + d[1] * forward[1] + d[2] * forward[2] < 0.15) {
          return; // behind the viewer
        }
        const point = new three.THREE.Vector3(d[0] * 100, d[1] * 100, d[2] * 100).project(camera);
        if (point.z > 1) {
          return;
        }
        const x = ((point.x + 1) / 2) * width;
        const y = ((1 - point.y) / 2) * height;
        const button = document.createElement("button");
        button.type = "button";
        button.className = "la-hotspot";
        button.style.left = x + "px";
        button.style.top = y + "px";
        button.setAttribute("aria-label", "Go to " + room(link.to).name);
        const arrow = document.createElement("span");
        arrow.className = "la-hotspot-arrow";
        arrow.textContent = "↑";
        const label = document.createElement("span");
        label.className = "la-hotspot-label";
        label.textContent = room(link.to).name;
        button.appendChild(arrow);
        button.appendChild(label);
        button.addEventListener("pointerdown", (event) => event.stopPropagation());
        button.addEventListener("click", () => follow(link));
        layer.appendChild(button);
      });
    }

    function render() {
      if (destroyed) {
        return;
      }
      if (three) {
        const [width, height] = size();
        three.renderer.setSize(width, height, false);
        three.camera.aspect = width / height;
        three.camera.fov = fov;
        three.camera.updateProjectionMatrix();
        const d = direction(yaw, pitch);
        three.camera.lookAt(d[0], d[1], d[2]);
        three.renderer.render(three.scene, three.camera);
      }
      renderHotspots();
    }

    function textureFor(current, onReady) {
      if (textures.has(current.id)) {
        onReady(textures.get(current.id));
        return;
      }
      const THREE = three.THREE;
      const img = new Image();
      img.onload = () => {
        let source = img;
        const max = three.renderer.capabilities.maxTextureSize || 4096;
        if (img.naturalWidth > max) {
          const canvas = document.createElement("canvas");
          canvas.width = max;
          canvas.height = Math.round((max * img.naturalHeight) / img.naturalWidth);
          canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
          source = canvas;
        }
        const texture = new THREE.Texture(source);
        texture.encoding = THREE.sRGBEncoding;
        texture.minFilter = THREE.LinearFilter;
        texture.generateMipmaps = false;
        texture.needsUpdate = true;
        textures.set(current.id, texture);
        onReady(texture);
      };
      img.src = current.image;
    }

    function showRoom(id, startYaw) {
      const current = room(id);
      if (!current) {
        return;
      }
      roomId = id;
      yaw = wrapYaw(startYaw == null ? current.startYaw || 0 : startYaw);
      pitch = 0;
      title.textContent = current.name;
      title.hidden = !current.name;
      if (three) {
        textureFor(current, (texture) => {
          if (roomId !== id || destroyed) {
            return;
          }
          three.material.map = texture;
          three.material.color.set(0xffffff);
          three.material.needsUpdate = true;
          render();
        });
      } else {
        flatImg.src = current.image;
      }
      render();
      if (opts.onRoomChange) {
        opts.onRoomChange(id);
      }
    }

    function follow(link) {
      fade.classList.add("is-on");
      global.setTimeout(() => {
        const target = room(link.to);
        showRoom(link.to, target ? target.startYaw || 0 : 0);
        global.setTimeout(() => fade.classList.remove("is-on"), 30);
      }, 230);
    }

    // -- interaction -----------------------------------------------------
    let drag = null;
    container.addEventListener("pointerdown", (event) => {
      drag = { x: event.clientX, y: event.clientY, yaw, pitch, id: event.pointerId };
      container.classList.add("is-dragging");
      if (container.setPointerCapture) {
        try {
          container.setPointerCapture(event.pointerId);
        } catch (err) {
          /* not every browser lets every pointer be captured */
        }
      }
      container.focus();
    });
    container.addEventListener("pointermove", (event) => {
      if (!drag || event.pointerId !== drag.id) {
        return;
      }
      const perPixel = fov / size()[1];
      yaw = wrapYaw(drag.yaw - (event.clientX - drag.x) * perPixel);
      pitch = clamp(drag.pitch + (event.clientY - drag.y) * perPixel, -MAX_PITCH, MAX_PITCH);
      render();
    });
    const endDrag = () => {
      drag = null;
      container.classList.remove("is-dragging");
    };
    container.addEventListener("pointerup", endDrag);
    container.addEventListener("pointercancel", endDrag);
    container.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        fov = clamp(fov + event.deltaY * 0.05, MIN_FOV, MAX_FOV);
        render();
      },
      { passive: false }
    );
    container.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[event.key];
      if (step) {
        event.preventDefault();
        yaw = wrapYaw(yaw + step[0]);
        pitch = clamp(pitch + step[1], -MAX_PITCH, MAX_PITCH);
        render();
      } else if (event.key === "+" || event.key === "=") {
        fov = clamp(fov - 5, MIN_FOV, MAX_FOV);
        render();
      } else if (event.key === "-") {
        fov = clamp(fov + 5, MIN_FOV, MAX_FOV);
        render();
      }
    });
    if (global.ResizeObserver) {
      resizeObserver = new global.ResizeObserver(() => render());
      resizeObserver.observe(container);
    } else {
      global.addEventListener("resize", render);
    }

    return {
      setTour(next) {
        tour = next || { rooms: [] };
        const ids = new Set((tour.rooms || []).map((r) => r.id));
        Array.from(textures.keys()).forEach((id) => {
          if (!ids.has(id)) {
            textures.get(id).dispose();
            textures.delete(id);
          }
        });
        if (roomId && !ids.has(roomId)) {
          roomId = null;
          title.hidden = true;
          if (three) {
            three.material.map = null;
            three.material.color.set(0x222222);
            three.material.needsUpdate = true;
          }
        }
        render();
      },
      showRoom,
      getView() {
        return { yaw: Math.round(yaw * 10) / 10, pitch: Math.round(pitch * 10) / 10, fov };
      },
      setView(nextYaw, nextPitch) {
        yaw = wrapYaw(nextYaw);
        pitch = clamp(nextPitch || 0, -MAX_PITCH, MAX_PITCH);
        render();
      },
      currentRoomId() {
        return roomId;
      },
      is3d() {
        return !!three;
      },
      refresh: render,
      destroy() {
        destroyed = true;
        if (resizeObserver) {
          resizeObserver.disconnect();
        }
        textures.forEach((texture) => texture.dispose());
        textures.clear();
        if (three) {
          three.renderer.dispose();
        }
        container.innerHTML = "";
      },
    };
  }

  // The read-only player an exported tour runs: the viewer plus a row of
  // room buttons.
  function mountTour(container, tour) {
    injectStyle();
    container.innerHTML = "";
    const stage = document.createElement("div");
    // Inline size wins over the .la-viewer rule (width/height 100%), so the
    // viewer fills the space above the room menu.
    stage.style.cssText =
      "position:absolute;left:0;right:0;top:0;bottom:52px;width:auto;height:auto;min-height:0;";
    const menu = document.createElement("nav");
    menu.style.cssText =
      "position:absolute;left:0;right:0;bottom:0;height:52px;display:flex;gap:8px;align-items:center;" +
      "justify-content:center;flex-wrap:wrap;padding:6px;background:#11141b;";
    if (global.getComputedStyle(container).position === "static") {
      container.style.position = "relative";
    }
    container.appendChild(stage);
    container.appendChild(menu);
    const buttons = new Map();
    const viewer = createViewer(stage, {
      onRoomChange(id) {
        buttons.forEach((button, key) => {
          button.style.background = key === id ? "#4f7cff" : "#262c3a";
        });
      },
    });
    (tour.rooms || []).forEach((r) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = r.name;
      button.style.cssText =
        "padding:7px 14px;border:0;border-radius:6px;color:#fff;background:#262c3a;cursor:pointer;" +
        "font:600 13px system-ui,sans-serif;";
      button.addEventListener("click", () => viewer.showRoom(r.id));
      buttons.set(r.id, button);
      menu.appendChild(button);
    });
    viewer.setTour(tour);
    const first = tour.start || ((tour.rooms || [])[0] || {}).id;
    if (first) {
      viewer.showRoom(first);
    }
    return viewer;
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  // Inline JS safely inside <script>: a literal "</script" would end the tag.
  function scriptSafe(source) {
    return String(source).replace(/<\/script/gi, "<\\/script");
  }

  // Whoever opens an exported tour hasn't seen the app's own note about this.
  const AI_NOTICE =
    "Made from photos. AI invented the parts the photos didn't show, such as walls, ceilings and floors.";

  function buildExportHtml(tour, threeSource, viewerSource) {
    const clean = {
      title: tour.title || "Look-around tour",
      start: tour.start || null,
      rooms: (tour.rooms || []).map((r) => ({
        id: r.id,
        name: r.name,
        image: r.image,
        startYaw: r.startYaw || 0,
        links: (r.links || []).map((l) => ({ to: l.to, yaw: l.yaw, pitch: l.pitch })),
      })),
    };
    const data = scriptSafe(JSON.stringify(clean));
    return (
      "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\" />\n" +
      "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n" +
      "<title>" + escapeHtml(clean.title) + "</title>\n" +
      "<style>html,body{margin:0;height:100%;background:#0b0d12;}" +
      "body{display:flex;flex-direction:column;}#tour{position:relative;flex:1;min-height:0;}" +
      "#ai-notice{margin:0;padding:8px 12px;background:#11141b;color:#e6e9f0;text-align:center;" +
      "font:14px/1.4 system-ui,sans-serif;}" +
      ".la-viewer{border-radius:0;}</style>\n</head>\n<body>\n" +
      "<p id=\"ai-notice\">" + escapeHtml(AI_NOTICE) + "</p>\n<div id=\"tour\"></div>\n" +
      "<!-- three.js r128, MIT License, Copyright 2010-2021 Three.js Authors -->\n" +
      "<script>\n" + scriptSafe(threeSource) + "\n</script>\n" +
      "<script>\n" + scriptSafe(viewerSource) + "\n</script>\n" +
      "<script>\nOfflineAI.LookAround.mountTour(document.getElementById(\"tour\"), " + data + ");\n</script>\n" +
      "</body>\n</html>\n"
    );
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.LookAround = { createViewer, mountTour, buildExportHtml, direction, wrapYaw };
})(window);
