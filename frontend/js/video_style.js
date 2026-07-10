/*
 * video_style.js -- Video Studio Style pane (Task 7.4: preset restyle over V2V).
 *
 * Plain JS, no framework/build (same convention as every other page). Drives the
 * Style panel (#vs-style-panel), which video_studio.js shows when the "Style"
 * mode tab is active. Talks to /api/video_studio/*:
 *   GET  /style/presets           the style presets + caps + the expectation copy
 *   POST /style                   clip + preset + strength -> a pollable job
 *   GET  /job/{id}                poll step progress + ETA + the clip (shared route)
 *   GET  /result/{id}/{name}      the clip download (shared route; mp4 / animated webp)
 *
 * Style mode is a THIN layer over the Task-7.1 V2V recipe: a short clip is
 * restyled in a chosen preset (anime / watercolor / cinematic film-look /
 * claymation / …) at a subtle<->strong strength, while its motion + composition
 * survive. The pane shows the caps + the "short clips, several minutes to render"
 * expectation UP FRONT, a preset picker, a strength slider (which reflects the
 * real bounded denoise), and the result + download.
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

  // ---- caps + presets ------------------------------------------------------
  function loadPresets() {
    getJSON(BASE + "/style/presets").then(function (body) {
      var caps = body.caps;
      $("st-expectation").textContent = caps.expectation;
      $("st-caps").textContent =
        "Caps: up to " + caps.max_seconds + "s at " + caps.fps + " fps, long edge ≤ " +
        caps.max_edge + " px · restyle over Wan2.2 TI2V-5B V2V (runs alone, est ≈ " +
        caps.est_peak_vram_gb + " GB, margin " + caps.vram_margin_gb + " GB under 16 GB).";
      presets = caps.presets || [];
      selected = caps.default_preset || (presets[0] && presets[0].id) || null;
      renderPresets();
      if (caps.strength) {
        $("st-strength").min = caps.strength.min;
        $("st-strength").max = caps.strength.max;
        $("st-strength").value = caps.strength.default;
      }
      $("st-seconds").max = caps.max_seconds;
      updateStrengthLabel();
      if (!body.capability.available) {
        $("st-style").disabled = true;
        $("st-error").textContent = body.capability.reason;
        $("st-error").classList.remove("vs-hidden");
      }
    }).catch(function (err) {
      $("st-expectation").textContent = "Could not load styles: " + err.message;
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
      card.addEventListener("click", function () {
        selected = p.id;
        Array.prototype.forEach.call(host.children, function (c) {
          c.classList.toggle("active", c.dataset.preset === selected);
        });
        updateStrengthLabel();
      });
      host.appendChild(card);
    });
  }

  function currentPreset() {
    for (var i = 0; i < presets.length; i++) {
      if (presets[i].id === selected) return presets[i];
    }
    return null;
  }

  // Reflect the real bounded denoise the strength maps to, for an honest slider.
  function updateStrengthLabel() {
    var s = parseFloat($("st-strength").value);
    var word = s <= 0.34 ? "subtle" : (s >= 0.67 ? "strong" : "balanced");
    var label = s.toFixed(2) + " — " + word;
    var p = currentPreset();
    if (p && typeof p.denoise_lo === "number" && typeof p.denoise_hi === "number") {
      var denoise = p.denoise_lo + (p.denoise_hi - p.denoise_lo) * s;
      label += " (denoise ≈ " + denoise.toFixed(2) + ")";
    }
    $("st-strength-val").textContent = label;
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

  // ---- restyle + poll ------------------------------------------------------
  function showProgress(show) { $("st-progress").classList.toggle("show", show); }
  function showResult(show) { $("st-result").classList.toggle("show", show); }
  function setError(msg) {
    if (msg) { $("st-error").textContent = msg; $("st-error").classList.remove("vs-hidden"); }
    else { $("st-error").classList.add("vs-hidden"); }
  }

  function restyle() {
    setError(null);
    showResult(false);
    if (!clipDataUrl) { setError("Choose a source clip to restyle."); return; }
    if (!selected) { setError("Pick a style preset."); return; }

    var payload = {
      clip: clipDataUrl,
      preset: selected,
      strength: parseFloat($("st-strength").value),
      prompt: $("st-prompt").value.trim() || null,
      seconds: parseFloat($("st-seconds").value),
      edge: parseInt($("st-edge").value, 10),
      seed: $("st-seed").value ? parseInt($("st-seed").value, 10) : null,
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
    pollTimer = setInterval(function () {
      getJSON(BASE + "/job/" + encodeURIComponent(jobId)).then(function (job) {
        $("st-bar-fill").style.width = Math.round((job.progress || 0) * 100) + "%";
        $("st-phase").textContent = job.phase || "Working…";
        if (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status === "running") {
          $("st-eta").textContent = "~" + Math.ceil(job.eta_seconds) + "s left" +
            (job.step ? " (step " + job.step + "/" + job.total_steps + ")" : "");
        } else {
          $("st-eta").textContent = "";
        }
        if (job.meta && job.meta.vram_margin_gb !== undefined) {
          $("st-vram").textContent = "Peak VRAM est ≈ " + job.meta.est_peak_vram_gb +
            " GB (margin " + job.meta.vram_margin_gb + " GB under 16 GB); Wan holds the GPU exclusively.";
        }
        if (job.status === "complete") { finishPoll(); renderResult(job); }
        else if (job.status === "error") { finishPoll(); showProgress(false); setError(job.error || "the restyle failed"); }
        else if (job.status === "cancelled") { finishPoll(); showProgress(false); setError("cancelled"); }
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
      el.alt = "restyled clip";
    }
    player.appendChild(el);
    var dl = $("st-download");
    dl.href = clip.download_url;
    dl.setAttribute("download", clip.download_name || clip.filename);
    dl.textContent = "Download " + (clip.mime.indexOf("video/") === 0 ? "mp4" : "clip");
    var st = (job.meta && job.meta.style) || {};
    $("st-result-meta").textContent =
      (st.label ? st.label + " · " : "") +
      "~" + Math.round(clip.seconds) + "s · " + clip.fps + " fps · " +
      clip.frames + " frames · " + clip.mime;
    var notes = [];
    if (st.label) {
      notes.push("Restyled as " + st.label + " at strength " +
        Number(st.strength).toFixed(2) + " (denoise " + Number(st.denoise).toFixed(2) +
        ", bounded to keep the original motion & composition).");
    }
    $("st-notes").textContent = notes.join(" ");
    showResult(true);
  }

  // ---- wiring --------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", function () {
    if (!$("vs-style-panel")) { return; }
    loadPresets();
    wireDropzone("st-clip-drop", "st-clip-input", "st-clip-hint", function (url) { clipDataUrl = url; });
    $("st-strength").addEventListener("input", updateStrengthLabel);
    $("st-seconds").addEventListener("input", function () { $("st-seconds-val").textContent = $("st-seconds").value; });
    $("st-style").addEventListener("click", restyle);
  });
})();
