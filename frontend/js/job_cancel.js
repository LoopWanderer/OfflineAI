/*
 * job_cancel.js -- the Cancel button beside a job's progress bar.
 *
 * On every page with jobs (the owner's answer P, 2026-12-16). It stops that job alone:
 * other jobs, finished results and uploads stay, and so do the loaded models. The page
 * finds out by asking for its job as it always does: the job then says why it ended.
 *
 *   OfflineAI.showCancel(progressBox, jobId, { label, question })
 *     puts the button into the box that shows the job's progress. Call it when the page
 *     starts to follow a job; the button goes with the box.
 *   OfflineAI.cancelButton(jobId, { label, question })
 *     the button itself, for a page that places it on its own (the Knowledge Base).
 *
 * `question`: asked first, for a job whose loss hurts (a LoRA training).
 *
 * Plain JS, no framework, no build step.
 */

(function (global) {
  "use strict";

  function cancelButton(jobId, { label = "Cancel", question = "" } = {}) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "job-cancel";
    button.textContent = label;
    button.addEventListener("click", async () => {
      if (question && !global.confirm(question)) {
        return;
      }
      button.disabled = true;
      button.textContent = "Stopping…";
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
        if (!response.ok) {
          throw new Error(`status ${response.status}`);
        }
      } catch (err) {
        console.error("job_cancel: could not cancel", jobId, err);
        button.disabled = false;
        button.textContent = "Couldn't stop it. Try again";
      }
    });
    return button;
  }

  function showCancel(box, jobId, options) {
    if (!box || !jobId) {
      return;
    }
    const last = box.querySelector(".job-cancel");
    const button = cancelButton(jobId, options);
    if (last) {
      last.replaceWith(button); // the job before
    } else {
      box.appendChild(button);
    }
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.cancelButton = cancelButton;
  global.OfflineAI.showCancel = showCancel;
})(window);
