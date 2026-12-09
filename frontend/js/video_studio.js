/*
 * video_studio.js -- Video Studio mode tabs.
 *
 * Plain JS, no framework/build (same convention as every other page). The
 * page has three modes, each a separate panel driven by its own script:
 *
 *   Face Swap  #vs-faceswap-panel  frontend/js/video_faceswap.js
 *   Upscale    #vs-upscale-panel   frontend/js/video_upscale.js (+ enhance)
 *   Style      #vs-style-panel     frontend/js/video_style.js
 *
 * This file only switches which panel is visible. The Generate mode
 * (text/image/video-to-video) was removed on 2026-12-08.
 */

(function () {
  "use strict";

  var PANELS = {
    faceswap: "vs-faceswap-panel",
    upscale: "vs-upscale-panel",
    style: "vs-style-panel",
  };

  function setMode(next) {
    if (!PANELS[next]) return;
    Array.prototype.forEach.call(document.querySelectorAll(".vs-mode-tab"), function (tab) {
      tab.classList.toggle("active", tab.dataset.mode === next);
    });
    Object.keys(PANELS).forEach(function (mode) {
      var panel = document.getElementById(PANELS[mode]);
      if (panel) panel.classList.toggle("vs-hidden", mode !== next);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    Array.prototype.forEach.call(document.querySelectorAll(".vs-mode-tab"), function (tab) {
      tab.addEventListener("click", function () { setMode(tab.dataset.mode); });
    });
    setMode("faceswap");
  });
})();
