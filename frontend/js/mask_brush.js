/*
 * mask_brush.js -- the Image Studio inpaint mask-brush canvas (Task 2.4).
 *
 * `01_PROJECT_DESIGN.md` §4.2 "Edit" / §4.2b "Inpaint / outpaint": inpainting
 * needs the user to PAINT the region to regenerate, precisely. This module is
 * a small, framework-free brush canvas laid over the uploaded image:
 *
 *   - `setImage(dataUrl)`  show an image and reset the mask (null hides it);
 *   - paint with the pointer (mouse / touch / pen) in a semi-transparent
 *     overlay so the picture stays visible underneath;
 *   - an adjustable brush size and a one-click "Clear mask";
 *   - `exportMask()`  render the painted strokes to a black/white PNG at the
 *     image's NATURAL resolution (white = the region to inpaint), or `null`
 *     if nothing was painted -- the backend FLUX.1-Fill recipe consumes this
 *     as the mask, so the model regenerates exactly the brushed pixels.
 *
 * The paint canvas is kept at the image's natural resolution and displayed
 * scaled via CSS, so pointer coordinates map straight through (scaled by the
 * canvas/displayed ratio) and `exportMask()` needs no resampling -- the mask
 * lines up 1:1 with the image the backend resizes alongside it.
 *
 * Options: `stage` (the element or its id), `brushSize`, and `paint`, the
 * on-screen colour (Furnish's "Keep this" brush paints green, KI-270).
 *
 * Exposed as `OfflineAI.createMaskBrush(...)`. Plain JS, no framework, no CDN.
 */

(function (global) {
  "use strict";

  // The visible brush colour (semi-transparent so the image shows through).
  // Any painted pixel -- regardless of this colour/alpha -- becomes solid white
  // in the exported mask, so tweaking this only changes the on-screen feel.
  const PAINT_RGBA = "rgba(255, 74, 74, 0.55)";
  // A painted pixel counts toward the mask when its alpha clears this (0-255).
  const MASK_ALPHA_THRESHOLD = 16;

  function createMaskBrush(options) {
    const opts = options || {};
    const stage = typeof opts.stage === "string" ? document.getElementById(opts.stage) : opts.stage;
    if (!stage) {
      return null;
    }

    let naturalWidth = 0;
    let naturalHeight = 0;
    let brushSize = opts.brushSize || 32; // display pixels
    const paint = opts.paint || PAINT_RGBA;
    let painted = false;
    let drawing = false;
    let lastPoint = null;

    // Build the DOM once: a wrapper holding the base <img> and the paint
    // <canvas> stacked on top. Cleared/rebuilt whenever the image changes.
    stage.classList.add("mask-brush-stage");
    const wrap = document.createElement("div");
    wrap.className = "mask-brush-wrap";
    const img = document.createElement("img");
    img.className = "mask-brush-img";
    img.alt = "Image to edit";
    const canvas = document.createElement("canvas");
    canvas.className = "mask-brush-canvas";
    wrap.appendChild(img);
    wrap.appendChild(canvas);
    stage.appendChild(wrap);
    const ctx = canvas.getContext("2d");

    function clear() {
      if (naturalWidth && naturalHeight) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
      painted = false;
    }

    function setImage(dataUrl) {
      if (!dataUrl) {
        naturalWidth = naturalHeight = 0;
        painted = false;
        img.removeAttribute("src");
        stage.hidden = true;
        return;
      }
      const loader = new Image();
      loader.onload = function () {
        naturalWidth = loader.naturalWidth || loader.width;
        naturalHeight = loader.naturalHeight || loader.height;
        canvas.width = naturalWidth;
        canvas.height = naturalHeight;
        img.src = dataUrl;
        clear();
        stage.hidden = false;
      };
      loader.src = dataUrl;
    }

    function setBrushSize(size) {
      const parsed = Number(size);
      if (Number.isFinite(parsed) && parsed > 0) {
        brushSize = parsed;
      }
    }

    // Map a pointer event to canvas (natural-resolution) coordinates.
    function toCanvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) {
        return { x: 0, y: 0, radius: brushSize };
      }
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      return {
        x: (event.clientX - rect.left) * scaleX,
        y: (event.clientY - rect.top) * scaleY,
        // Keep the on-screen brush size constant by scaling the radius into
        // canvas space (average the two axes for non-uniform CSS scaling).
        radius: (brushSize * (scaleX + scaleY)) / 4,
      };
    }

    function stamp(point) {
      ctx.fillStyle = paint;
      ctx.beginPath();
      ctx.arc(point.x, point.y, Math.max(1, point.radius), 0, Math.PI * 2);
      ctx.fill();
    }

    function stroke(from, to) {
      // A thick line between the two sampled points so fast strokes stay solid.
      ctx.strokeStyle = paint;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = Math.max(1, to.radius) * 2;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }

    function onPointerDown(event) {
      if (!naturalWidth) {
        return;
      }
      event.preventDefault();
      drawing = true;
      painted = true;
      const point = toCanvasPoint(event);
      lastPoint = point;
      stamp(point);
      if (canvas.setPointerCapture && event.pointerId !== undefined) {
        try {
          canvas.setPointerCapture(event.pointerId);
        } catch (err) {
          /* capture is best-effort */
        }
      }
    }

    function onPointerMove(event) {
      if (!drawing) {
        return;
      }
      event.preventDefault();
      const point = toCanvasPoint(event);
      if (lastPoint) {
        stroke(lastPoint, point);
      }
      stamp(point);
      lastPoint = point;
    }

    function onPointerUp() {
      drawing = false;
      lastPoint = null;
    }

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);

    function hasStrokes() {
      return painted && naturalWidth > 0;
    }

    // Render the painted strokes to a black/white PNG at natural resolution:
    // white where painted (the region to inpaint), black elsewhere. Returns
    // a data URL, or null when nothing has been painted.
    function exportMask() {
      if (!hasStrokes()) {
        return null;
      }
      const src = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const out = document.createElement("canvas");
      out.width = canvas.width;
      out.height = canvas.height;
      const outCtx = out.getContext("2d");
      const maskData = outCtx.createImageData(canvas.width, canvas.height);
      const s = src.data;
      const m = maskData.data;
      for (let i = 0; i < s.length; i += 4) {
        const on = s[i + 3] > MASK_ALPHA_THRESHOLD ? 255 : 0;
        m[i] = on;
        m[i + 1] = on;
        m[i + 2] = on;
        m[i + 3] = 255;
      }
      outCtx.putImageData(maskData, 0, 0);
      return out.toDataURL("image/png");
    }

    stage.hidden = true;
    return { setImage: setImage, setBrushSize: setBrushSize, clear: clear, exportMask: exportMask, hasStrokes: hasStrokes };
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.createMaskBrush = createMaskBrush;
})(window);
