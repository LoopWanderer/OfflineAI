/*
 * resource_meter.js -- always-visible VRAM/RAM bars.
 *
 * Included on every page (index.html + every frontend/pages/*.html) right
 * after api.js. Polls GET /api/resources every ~2s and fills in the two
 * bars already present in each page's <header class="topbar"> markup:
 *   #vram-fill / #vram-value   #ram-fill / #ram-value
 *
 * Plain JS, no framework, no build step. Built in Task 0.3
 * (dev_phases/PHASE_0_FOUNDATION.md).
 */

(function (global) {
  "use strict";

  const POLL_INTERVAL_MS = 2000;
  // Fraction of total at which a bar switches to the "warn" fill color
  // (--meter-fill-warn in style.css).
  const WARN_RATIO = 0.85;

  function updateMeter(prefix, reading) {
    const fill = document.getElementById(`${prefix}-fill`);
    const value = document.getElementById(`${prefix}-value`);
    if (!fill || !value || !reading) {
      return;
    }

    const used = reading.used_gb;
    const total = reading.total_gb;
    const ratio = total > 0 ? used / total : 0;

    fill.style.width = `${Math.max(0, Math.min(100, ratio * 100))}%`;
    fill.classList.toggle("meter-fill-warn", ratio >= WARN_RATIO);
    value.textContent = `${used.toFixed(1)} / ${total.toFixed(1)} GB`;
  }

  async function poll() {
    try {
      const resources = await global.OfflineAI.api.getResources();
      updateMeter("vram", resources.vram);
      updateMeter("ram", resources.ram);
    } catch (err) {
      console.error("resource_meter: failed to poll /api/resources", err);
    }
  }

  poll();
  setInterval(poll, POLL_INTERVAL_MS);
})(window);
