/*
 * release_vram.js -- dashboard "Release VRAM" button.
 *
 * Included on every page right after api.js and resource_meter.js. Wires
 * up #release-vram-btn (present in every page's <header class="topbar">
 * markup, disabled by default until this script enables it) to
 * POST /api/vram/release, flashing a confirmation on the button itself.
 *
 * The button stays the panic button: it stops every running job, on every
 * page, and frees everything (the owner's answer O, 2026-12-15). While a job
 * is running it first asks "A job is running. Stop it and free the GPU?" --
 * Cancel does nothing, OK stops it, and its page says so. With no
 * job running it asks nothing (the owner's decision B6, 2026-12-15). Whether a
 * job runs comes from GET /api/jobs/running (`running_jobs`); if that check
 * itself fails, the button frees the GPU without asking, as before.
 *
 * Freeing memory for real (Model Manager release_all()) lands in Task
 * 0.4 -- this task wires the button to the stub route in backend/main.py
 * so the click round-trip works end-to-end today.
 *
 * Plain JS, no framework, no build step. Built in Task 0.3
 * (dev_phases/PHASE_0_FOUNDATION.md).
 */

(function (global) {
  "use strict";

  const FLASH_DURATION_MS = 1500;
  const CONFIRM_WHILE_A_JOB_RUNS = "A job is running. Stop it and free the GPU?";

  function flash(button, text, isError) {
    const original = button.dataset.originalLabel || button.textContent;
    button.dataset.originalLabel = original;
    button.textContent = text;
    button.classList.add(isError ? "btn-release-error" : "btn-release-flash");
    setTimeout(() => {
      button.textContent = original;
      button.classList.remove("btn-release-flash", "btn-release-error");
    }, FLASH_DURATION_MS);
  }

  async function jobsRunning() {
    try {
      const status = await global.OfflineAI.api.getRunningJobs();
      return (status && status.running_jobs) || [];
    } catch (err) {
      // The panic button must still work: free the GPU without asking.
      console.warn("release_vram: could not check for running jobs", err);
      return [];
    }
  }

  async function onReleaseClick(event) {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      const running = await jobsRunning();
      if (running.length > 0 && !global.confirm(CONFIRM_WHILE_A_JOB_RUNS)) {
        return; // Cancel does nothing
      }
      await global.OfflineAI.api.releaseVram();
      flash(button, "Released!", false);
    } catch (err) {
      console.error("release_vram: POST /api/vram/release failed", err);
      flash(button, "Failed -- see console", true);
    } finally {
      button.disabled = false;
    }
  }

  function init() {
    const button = document.getElementById("release-vram-btn");
    if (!button) {
      return;
    }
    button.disabled = false;
    button.removeAttribute("title");
    button.addEventListener("click", onReleaseClick);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})(window);
