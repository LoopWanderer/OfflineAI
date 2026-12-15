/*
 * api.js -- fetch() helpers to /api/...
 *
 * Plain JS, no framework, no build step, no CDN. Every page includes this
 * file and calls into the `OfflineAI.api` namespace instead of calling
 * fetch() directly, so the one place that knows the API shape is this file.
 *
 * Built in Task 0.2 (dev_phases/PHASE_0_FOUNDATION.md). Extended by later
 * tasks (0.3 adds resources/vram-release) without changing this module's
 * calling convention. The `wipeSession()` helper here is the interactive
 * (fetch) path; Task 0.8's page-leave wipe uses navigator.sendBeacon from
 * a dedicated `js/session_wipe.js` (a normal fetch is cancelled as the
 * page unloads, so the beacon lives separately).
 */

(function (global) {
  "use strict";

  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = body.detail || detail;
      } catch (err) {
        // Response had no JSON body -- keep the statusText.
      }
      throw new Error(`${options && options.method ? options.method : "GET"} ${path} failed: ${response.status} ${detail}`);
    }
    if (response.status === 204) {
      return null;
    }
    return response.json();
  }

  const api = {
    /** GET /api/products -- the six dashboard tiles. */
    getProducts() {
      return requestJSON("/api/products");
    },

    /** POST /api/products/{id}/activate -- confirms the product exists. */
    activateProduct(productId) {
      return requestJSON(`/api/products/${encodeURIComponent(productId)}/activate`, {
        method: "POST",
      });
    },

    /** POST /api/session/wipe -- clears a product's ephemeral session. */
    wipeSession(productId) {
      return requestJSON("/api/session/wipe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(productId ? { product_id: productId } : {}),
      });
    },

    /** GET /api/resources -- live {vram, ram} used_gb/total_gb readings. */
    getResources() {
      return requestJSON("/api/resources");
    },

    /** GET /api/jobs/running -- the plain names of the jobs running now
     *  (`running_jobs`); the Release VRAM button asks first while one runs. */
    getRunningJobs() {
      return requestJSON("/api/jobs/running");
    },

    /** POST /api/vram/release -- frees all GPU memory on demand. */
    releaseVram() {
      return requestJSON("/api/vram/release", { method: "POST" });
    },
  };

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.api = api;
})(window);
