// Dev mode only (backend/dev_mode.py inlines this into every HTML page it
// serves). Polls the backend; reloads the page when the backend restarted or
// an HTML/JS file changed, and swaps the stylesheets when only CSS changed.
(function () {
  "use strict";
  var STATE = "__STATE_PATH__";
  var POLL_MS = __POLL_MS__;
  var seen = null;

  function swapStylesheets() {
    var links = document.querySelectorAll('link[rel="stylesheet"]');
    for (var i = 0; i < links.length; i++) {
      var u = new URL(links[i].href, location.href);
      if (u.origin !== location.origin) continue;
      u.searchParams.set("_dev", String(Date.now()));
      links[i].href = u.toString();
    }
  }

  function tick() {
    fetch(STATE, { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (s) {
        if (!s) return;
        if (seen === null) { seen = s; return; }
        if (s.boot_id !== seen.boot_id || s.sig !== seen.sig) {
          location.reload();
          return;
        }
        if (s.css_sig !== seen.css_sig) { seen = s; swapStylesheets(); }
      })
      .catch(function () { /* backend restarting: try again next tick */ })
      .then(function () {
        setTimeout(tick, document.hidden ? POLL_MS * 3 : POLL_MS);
      });
  }

  tick();
})();
