/*
 * video_style.js -- Video Studio's Style pane: image-filter looks, and looks redrawn by AI.
 *
 * Plain JS, no framework/build (same convention as every other page). Drives the
 * Style panel (#vs-style-panel), which video_studio.js shows when the "Style"
 * mode tab is active. Talks to /api/video_studio/*:
 *   GET  /style/presets           the looks + the caps + the expectation copy
 *   POST /style                   clip + look + strength -> a pollable job
 *   GET  /job/{id}                poll its progress, ETA and clip
 *   GET  /result/{id}/{name}      the clip download
 *
 * The filter looks run on the processor. A redrawn look (preset.redrawn) uses the
 * graphics card for minutes, and the page says so when it is picked.
 */

(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var BASE = "/api/video_studio";
  var clipDataUrl = null;
  var pollTimer = null;
  var presets = [];
  var selected = null;  // the active preset id

  // ---- fetch helpers -------------------------------------------------------
  function getJSON(path) {
    return fetch(path).then(function (r) {
      if (!r.ok) return r.json().then(function (b) { throw new Error(b.detail || r.statusText); });
      return r.json();
    });
  }
  function postJSON(path, body) {
    return fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then(function (r) {
      if (!r.ok) return r.json().then(function (b) { throw new Error(b.detail || r.statusText); });
      return r.json();
    });
  }
  function fileToDataUrl(file) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () { resolve(reader.result); };
      reader.onerror = function () { reject(new Error("could not read the file")); };
      reader.readAsDataURL(file);
    });
  }

  // ---- caps + looks ------------------------------------------------------
  function loadPresets() {
    getJSON(BASE + "/style/presets").then(function (body) {
      var caps = body.caps;
      $("st-expectation").textContent = caps.expectation;
      $("st-caps").textContent =
        "Up to " + caps.max_seconds + " s or " + caps.max_frames + " frames, long edge up to " +
        caps.max_edge + " px. Your clip keeps its own size and frame rate.";
      presets = caps.presets || [];
      selected = caps.default_preset || (presets[0] && presets[0].id) || null;
      renderPresets();
      if (caps.strength) {
        $("st-strength").min = caps.strength.min;
        $("st-strength").max = caps.strength.max;
        $("st-strength").value = caps.strength.default;
      }
      updateStrengthLabel();
      updateForLook();
      if (!body.capability.available) {
        $("st-style").disabled = true;
        $("st-error").textContent = body.capability.reason;
        $("st-error").classList.remove("vs-hidden");
      }
    }).catch(function (err) {
      $("st-expectation").textContent = "Could not load the looks: " + err.message;
    });
  }

  function renderPresets() {
    var host = $("st-presets");
    host.innerHTML = "";
    presets.forEach(function (p) {
      var card = document.createElement("button");
      card.type = "button";
      card.className = "vs-preset" + (p.id === selected ? " active" : "");
      card.dataset.preset = p.id;
      var name = document.createElement("div");
      name.className = "vs-preset-name";
      name.textContent = p.label;
      var desc = document.createElement("div");
      desc.className = "vs-preset-desc";
      desc.textContent = p.description || "";
      card.appendChild(name);
      card.appendChild(desc);
      if (p.redrawn) {
        var warning = document.createElement("div");
        warning.className = "vs-preset-warning";
        warning.textContent = p.warning;
        card.appendChild(warning);
      }
      card.addEventListener("click", function () {
        selected = p.id;
        Array.prototype.forEach.call(host.children, function (c) {
          c.classList.toggle("active", c.dataset.preset === selected);
        });
        updateForLook();
      });
      host.appendChild(card);
    });
  }

  function updateStrengthLabel() {
    var s = parseFloat($("st-strength").value);
    $("st-strength-val").textContent = s <= 0.34 ? "subtle" : (s >= 0.67 ? "strong" : "balanced");
  }

  // The bars belong to the cinematic look only; the cost line depends on the kind of look.
  function updateForLook() {
    var look = presets.filter(function (p) { return p.id === selected; })[0] || {};
    $("st-letterbox-row").classList.toggle("vs-hidden", selected !== "cinematic");
    $("st-cost").textContent = look.redrawn
      ? look.warning + ". It uses the graphics card (up to about " + Math.round(look.vram_gb) +
        " GB) and takes about 5 minutes for a 2-second clip, about 10 for 5 seconds."
      : "This look uses no graphics memory.";
  }

  // ---- dropzone ------------------------------------------------------------
  function wireDropzone(dropId, inputId, hintId, onPicked) {
    var drop = $(dropId), input = $(inputId), hint = $(hintId);
    drop.addEventListener("click", function () { input.click(); });
    input.addEventListener("change", function () {
      if (input.files && input.files[0]) handle(input.files[0]);
    });
    ["dragover", "dragenter"].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add("active"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove("active"); });
    });
    drop.addEventListener("drop", function (e) {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handle(e.dataTransfer.files[0]);
    });
    function handle(file) {
      fileToDataUrl(file).then(function (url) {
        onPicked(url);
        var isVideo = file.type.indexOf("video/") === 0;
        hint.innerHTML = "";
        var el = document.createElement(isVideo ? "video" : "img");
        el.src = url;
        if (isVideo) { el.controls = true; el.muted = true; }
        hint.appendChild(el);
      });
    }
  }

  // ---- apply + poll ------------------------------------------------------
  function showProgress(show) { $("st-progress").classList.toggle("show", show); }
  function showResult(show) { $("st-result").classList.toggle("show", show); }
  function setError(msg) {
    if (msg) { $("st-error").textContent = msg; $("st-error").classList.remove("vs-hidden"); }
    else { $("st-error").classList.add("vs-hidden"); }
  }

  function applyLook() {
    setError(null);
    showResult(false);
    if (!clipDataUrl) { setError("Choose a source clip first."); return; }
    if (!selected) { setError("Pick a look."); return; }

    var payload = {
      clip: clipDataUrl,
      preset: selected,
      strength: parseFloat($("st-strength").value),
      letterbox: selected === "cinematic" && $("st-letterbox").checked,
    };

    $("st-style").disabled = true;
    showProgress(true);
    $("st-bar-fill").style.width = "0%";
    $("st-phase").textContent = "Submitting…";
    $("st-eta").textContent = "";

    postJSON(BASE + "/style", payload).then(function (job) {
      poll(job.id);
    }).catch(function (err) {
      $("st-style").disabled = false;
      showProgress(false);
      setError(err.message);
    });
  }

  function poll(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    window.OfflineAI.showCancel($("st-progress"), jobId);
    pollTimer = setInterval(function () {
      getJSON(BASE + "/job/" + encodeURIComponent(jobId)).then(function (job) {
        $("st-bar-fill").style.width = Math.round((job.progress || 0) * 100) + "%";
        $("st-phase").textContent = job.phase || "Working…";
        if (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status === "running") {
          $("st-eta").textContent = "~" + Math.ceil(job.eta_seconds) + "s left";
        } else {
          $("st-eta").textContent = "";
        }
        if (job.status === "complete") { finishPoll(); renderResult(job); }
        else if (job.status === "error") { finishPoll(); showProgress(false); setError(job.error || "the clip could not be styled"); }
        else if (job.status === "cancelled") { finishPoll(); showProgress(false); setError(job.error || "cancelled"); }
      }).catch(function (err) {
        finishPoll(); showProgress(false); setError(err.message);
      });
    }, 700);
  }

  function finishPoll() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    $("st-style").disabled = false;
  }

  function renderResult(job) {
    showProgress(false);
    var clip = (job.clips && job.clips[0]) || null;
    if (!clip) { setError("no clip returned"); return; }
    var player = $("st-player");
    player.innerHTML = "";
    var el;
    if (clip.mime.indexOf("video/") === 0) {
      el = document.createElement("video");
      el.src = clip.data_url;
      el.controls = true; el.autoplay = true; el.loop = true; el.muted = true;
    } else {
      el = document.createElement("img");
      el.src = clip.data_url;
      el.alt = "styled clip";
    }
    player.appendChild(el);
    var dl = $("st-download");
    dl.href = clip.download_url;
    dl.setAttribute("download", clip.download_name || clip.filename);
    dl.textContent = "Download " + (clip.mime.indexOf("video/") === 0 ? "mp4" : "clip");
    var meta = job.meta || {};
    var st = meta.style || {};
    var size = meta.clip ? " · " + meta.clip.width + " × " + meta.clip.height : "";
    $("st-result-meta").textContent =
      (st.label ? st.label + " · " : "") + clip.seconds.toFixed(1) + " s · " + clip.fps +
      " fps" + size;
    $("st-notes").textContent = [
      meta.audio_note ? meta.audio_note.charAt(0).toUpperCase() + meta.audio_note.slice(1) + "." : "",
      meta.truncate_note || "",
      meta.note || "",
    ].filter(Boolean).join(" ");
    showResult(true);
  }

  // ---- wiring --------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", function () {
    if (!$("vs-style-panel")) { return; }
    loadPresets();
    wireDropzone("st-clip-drop", "st-clip-input", "st-clip-hint", function (url) { clipDataUrl = url; });
    $("st-strength").addEventListener("input", updateStrengthLabel);
    $("st-style").addEventListener("click", applyLook);
  });
})();
