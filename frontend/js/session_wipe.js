/*
 * session_wipe.js -- wipe a product's ephemeral session when the user leaves.
 *
 * "Exit = wipe" (01_PROJECT_DESIGN.md Appendix A "Privacy & Ephemeral
 * Sessions" / "Exit = wipe"). A product page calls
 * `OfflineAI.wipeOnExit("<product_id>")` once; from then on, when the page
 * goes away, a `navigator.sendBeacon('/api/session/wipe', ...)` tells the
 * server to drop that product's in-memory session (chat turns, rolling
 * summary, transient results) and securely delete its temp-uploads folder,
 * and to unload service-style models immediately (backend/main.py ->
 * backend/session.py + backend/idle_policy.py).
 *
 * Why `pagehide` + `sendBeacon`:
 *   - `pagehide` fires on tab close, navigation away, AND when the page is
 *     frozen into the bfcache -- unlike `unload` it does not disable the
 *     bfcache, so it is the reliable "page is going away" signal.
 *   - `sendBeacon` queues the POST in the browser and delivers it even as
 *     the page is torn down (a normal fetch would be cancelled). It sends
 *     the Blob with its own Content-Type, so we tag it `application/json`
 *     and the FastAPI route parses it as the `{product_id}` body.
 *
 * `productId` may also be a function returning the id at exit time (Task
 * 6.1's Atelier shell: the page hosts FOUR sub-module product-scopes, and
 * which one is active changes as the user switches cards, so a fixed
 * string cannot name it). When the resolved id is falsy (e.g. the user
 * left from the bare picker with no sub-module open), no beacon is sent
 * at all -- there is nothing of that page's to wipe, and an empty
 * `{product_id: null}` would wipe EVERY product's session app-wide
 * (`backend/main.py`'s `wipe_session` no-id fallback), which a
 * page-with-nothing-open must never trigger.
 *
 * Plain JS, no framework, no build step, no CDN. Built in Task 0.8
 * (dev_phases/PHASE_0_FOUNDATION.md); the function form added in Task 6.1.
 */

(function (global) {
  "use strict";

  /**
   * Beacon a session wipe for `productId` whenever this page is left.
   *
   * @param {string|function(): (string|null|undefined)} productId  the
   *   product whose session to wipe (e.g. "text_hub"), or a function
   *   returning it at exit time.
   */
  function wipeOnExit(productId) {
    function beacon() {
      try {
        const id = typeof productId === "function" ? productId() : productId;
        if (!id) {
          return;
        }
        const blob = new Blob([JSON.stringify({ product_id: id })], {
          type: "application/json",
        });
        // Returns false if the browser could not queue the beacon; there
        // is nothing to fall back to while the page is unloading, so we
        // simply let it go.
        navigator.sendBeacon("/api/session/wipe", blob);
      } catch (err) {
        // The page is going away -- never let a wipe error surface.
      }
    }

    global.addEventListener("pagehide", beacon);
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.wipeOnExit = wipeOnExit;
})(window);
