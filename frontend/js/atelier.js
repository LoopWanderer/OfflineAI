/*
 * atelier.js -- the Atelier page: four-card sub-module picker + shell (Task 6.1).
 *
 * Drives frontend/pages/atelier.html against
 * backend/products/atelier/service.py:
 *
 *   GET  /api/atelier/modules           -> [{id, name, description, icon}]
 *                                          (the four picker cards)
 *   GET  /api/atelier/{module}/status   -> {module, product_id, active,
 *                                          loaded_models, estimated_vram_gb}
 *   POST /api/atelier/switch            -> {to_module, from_module} ->
 *                                          {status, unloaded, wiped_turns,
 *                                          wiped_results}
 *
 * Unlike Text Hub's four cards or Image Studio's mode switcher -- which all
 * share ONE product-scope -- each Atelier sub-module is its OWN
 * product-scope with the Model Manager/idle policy/session store
 * (01_PROJECT_DESIGN.md §7.1). So opening a card is not pure client-side
 * toggling: it calls POST /api/atelier/switch, which fires the UNLOAD hook
 * (backend/model_manager.py's ModelManager.unload_product(), which always
 * logs a line) and the SESSION-WIPE hook (backend/session.py's
 * SessionStore.wipe()) for the sub-module being LEFT, before the new one's
 * view shows. Opening a sub-module itself loads no model -- only that
 * sub-module's own feature handlers (Tasks 6.2+) do, on submit.
 *
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  // -------------------------------------------------------------------------
  // Fetch helper (mirrors api.js / text_hub.js's error convention).
  // -------------------------------------------------------------------------

  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = body.detail || detail;
      } catch (err) {
        // No JSON body -- keep the statusText.
      }
      throw new Error(
        `${(options && options.method) || "GET"} ${path} failed: ${response.status} ${detail}`
      );
    }
    return response.json();
  }

  const atelierApi = {
    listModules() {
      return requestJSON("/api/atelier/modules");
    },
    moduleStatus(moduleId) {
      return requestJSON(`/api/atelier/${encodeURIComponent(moduleId)}/status`);
    },
    switchModule(toModule, fromModule) {
      return requestJSON("/api/atelier/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          to_module: toModule || null,
          from_module: fromModule || null,
        }),
      });
    },
  };

  // The sub-module currently open (null == the bare picker, nothing open).
  // Read by session_wipe.js's dynamic wipeOnExit at page-leave time, since
  // this page hosts four product-scopes, not one fixed id.
  let activeModule = null;

  function moduleCards() {
    return Array.from(document.querySelectorAll(".hub-card[data-module]"));
  }

  function moduleViews() {
    return new Map(
      Array.from(document.querySelectorAll(".hub-view[data-module]")).map((view) => [
        view.dataset.module,
        view,
      ])
    );
  }

  function setActiveUI(moduleId) {
    for (const card of moduleCards()) {
      const isActive = card.dataset.module === moduleId;
      card.classList.toggle("is-active", isActive);
      card.setAttribute("aria-pressed", String(isActive));
    }
    for (const [id, view] of moduleViews()) {
      view.hidden = id !== moduleId;
    }
    const picker = document.getElementById("atelier-picker-intro");
    if (picker) {
      picker.hidden = Boolean(moduleId);
    }
  }

  async function refreshModuleStatus(moduleId) {
    const el = document.getElementById(`atelier-status-${moduleId}`);
    if (!el) {
      return;
    }
    el.textContent = "Checking loaded models…";
    try {
      const status = await atelierApi.moduleStatus(moduleId);
      el.textContent = status.active
        ? `Loaded models: ${status.loaded_models.join(", ") || "none"} (~${status.estimated_vram_gb.toFixed(1)} GB)`
        : "Loaded models: none — nothing loads until this sub-module's own submit button is used.";
    } catch (err) {
      el.textContent = "Could not read this sub-module's model status.";
    }
  }

  /**
   * Open `moduleId` (or `null` for the bare picker), firing the
   * unload+wipe hook for whatever sub-module was open before it via
   * POST /api/atelier/switch.
   */
  async function openModule(moduleId) {
    if (moduleId === activeModule) {
      return;
    }
    const previous = activeModule;
    activeModule = moduleId;
    setActiveUI(moduleId);
    // Before the server's answer, which can take seconds while models are unloaded: what
    // must end with the view, such as an open microphone, ends now.
    document.dispatchEvent(new CustomEvent("atelier:leaving", { detail: { module: previous } }));
    try {
      await atelierApi.switchModule(moduleId, previous);
    } catch (err) {
      console.error("atelier: module switch failed", err);
    }
    if (moduleId) {
      refreshModuleStatus(moduleId);
    }
    // Let a sub-module's own script react to being opened/left. The server-side
    // switch above wiped the previous sub-module's session, so a sub-module
    // that keeps client state (e.g. Language Teacher's course library) can
    // reload/reset here. A plain CustomEvent keeps atelier.js sub-module-agnostic.
    document.dispatchEvent(
      new CustomEvent("atelier:switch", { detail: { module: moduleId, previous } })
    );
  }

  function wireNav() {
    for (const card of moduleCards()) {
      card.addEventListener("click", () => openModule(card.dataset.module));
    }
    for (const backLink of document.querySelectorAll("[data-atelier-back]")) {
      backLink.addEventListener("click", (event) => {
        event.preventDefault();
        openModule(null);
      });
    }
  }

  function init() {
    wireNav();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.atelierApi = atelierApi;
  // The module open right up to page-leave (a card's data-module, e.g.
  // "wedding"), or null when the picker itself was showing.
  global.OfflineAI.atelierActiveModule = () => activeModule;
  // Read by session_wipe.js's dynamic wipeOnExit: the open module's SESSION id,
  // which the backend scopes as "atelier_<module>"
  // (backend/products/atelier/service.py product_id_for). Wiping the bare
  // module id wiped nothing (KI-130).
  global.OfflineAI.atelierActiveProductId = () =>
    activeModule ? `atelier_${activeModule}` : null;
})(window);
