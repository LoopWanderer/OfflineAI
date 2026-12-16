/*
 * video_upscale.js -- Video Studio Upscale pane (Task 7.3: per-frame Real-ESRGAN;
 * 2026-12-08: an optional "Enhance" pass before the upscale).
 *
 * Plain JS, no framework/build (same convention as every other page). Drives the
 * Upscale panel (#vs-upscale-panel), which video_studio.js shows when the
 * "Upscale" mode tab is active. Talks to /api/video_studio/upscale/*:
 *   GET  /upscale/caps               hard caps + the honest expectation copy
 *   POST /upscale                    clip -> a pollable per-frame job
 *   GET  /upscale/job/{id}           poll per-frame progress + ETA + the clips
 *   GET  /upscale/result/{id}/{name} a clip download (before or after; mp4/webp)
 *
 * A short clip in -> every frame upscaled (2x/4x) via Real-ESRGAN, with the
 * ORIGINAL AUDIO kept. Base-independent (no Flux base loaded). The pane
 * shows the caps + expectation UP FRONT (per-frame upscaling is slow), per-frame
 * progress with an ETA, and a SIDE-BY-SIDE before/after preview + download.
 */

(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var BASE = "/api/video_studio/upscale";
  var clipDataUrl = null;
  var pollTimer = null;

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

  // ---- caps + expectation --------------------------------------------------
  function loadCaps() {
    getJSON(BASE + "/caps").then(function (body) {
      var caps = body.caps;
      $("up-expectation").firstChild.textContent = caps.expectation + " ";
      $("up-caps").textContent =
        "Caps: up to " + caps.max_seconds + "s (≤ " + caps.max_frames +
        " frames), source long edge ≤ " + caps.max_edge + " px · Real-ESRGAN, " +
        "base-independent (est ≈ " + caps.est_peak_vram_gb + " GB, margin " +
        caps.vram_margin_gb + " GB under 16 GB — no diffusion base loads).";
      if (!body.capability.available) {
        $("up-upscale").disabled = true;
        $("up-error").textContent = body.capability.reason;
        $("up-error").classList.remove("vs-hidden");
      }
    }).catch(function (err) {
      $("up-expectation").firstChild.textContent = "Could not load caps: " + err.message + " ";
    });
  }

  // ---- dropzone --------------------------------------------------------------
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

  // ---- upscale + poll --------------------------------------------------------
  function showProgress(show) { $("up-progress").classList.toggle("show", show); }
  function showResult(show) { $("up-result").classList.toggle("show", show); }
  function setError(msg) {
    if (msg) { $("up-error").textContent = msg; $("up-error").classList.remove("vs-hidden"); }
    else { $("up-error").classList.add("vs-hidden"); }
  }

  function upscale() {
    setError(null);
    showResult(false);
    if (!clipDataUrl) { setError("Choose a clip to upscale."); return; }

    var payload = {
      clip: clipDataUrl,
      scale: parseInt($("up-scale").value, 10),
    };
    if ($("up-enhance").checked) {
      payload.enhance = {
        auto_fix: $("up-enhance-autofix").checked,
        denoise: $("up-enhance-denoise").value,
        sharpen: parseFloat($("up-enhance-sharpen").value),
        face_restore: $("up-enhance-face").checked,
      };
    }

    $("up-upscale").disabled = true;
    showProgress(true);
    $("up-bar-fill").style.width = "0%";
    $("up-phase").textContent = "Submitting…";
    $("up-eta").textContent = "";

    postJSON(BASE, payload).then(function (job) {
      poll(job.id);
    }).catch(function (err) {
      $("up-upscale").disabled = false;
      showProgress(false);
      setError(err.message);
    });
  }

  function poll(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    window.OfflineAI.showCancel($("up-progress"), jobId);
    pollTimer = setInterval(function () {
      getJSON(BASE + "/job/" + encodeURIComponent(jobId)).then(function (job) {
        $("up-bar-fill").style.width = Math.round((job.progress || 0) * 100) + "%";
        $("up-phase").textContent = job.phase || "Working…";
        if (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status === "running") {
          $("up-eta").textContent = "~" + Math.ceil(job.eta_seconds) + "s left" +
            (job.step ? " (frame " + job.step + "/" + job.total_steps + ")" : "");
        } else {
          $("up-eta").textContent = "";
        }
        if (job.meta && job.meta.vram_margin_gb !== undefined) {
          $("up-vram").textContent = "Peak VRAM est ≈ " + job.meta.est_peak_vram_gb +
            " GB (margin " + job.meta.vram_margin_gb + " GB under 16 GB) — base-independent, " +
            "no Flux base loaded.";
        }
        if (job.status === "complete") { finishPoll(); renderResult(job); }
        else if (job.status === "error") { finishPoll(); showProgress(false); setError(job.error || "the upscale failed"); }
        else if (job.status === "cancelled") { finishPoll(); showProgress(false); setError(job.error || "cancelled"); }
      }).catch(function (err) {
        finishPoll(); showProgress(false); setError(err.message);
      });
    }, 700);
  }

  function finishPoll() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    $("up-upscale").disabled = false;
  }

  function renderClip(playerId, downloadId, clip, altText) {
    var player = $(playerId);
    player.innerHTML = "";
    var el;
    if (clip.mime.indexOf("video/") === 0) {
      el = document.createElement("video");
      el.src = clip.data_url;
      el.controls = true; el.loop = true; el.muted = true;
    } else {
      el = document.createElement("img");
      el.src = clip.data_url;
      el.alt = altText;
    }
    player.appendChild(el);
    var dl = $(downloadId);
    dl.href = clip.download_url;
    dl.setAttribute("download", clip.download_name || clip.filename);
    dl.textContent = "Download " + (clip.mime.indexOf("video/") === 0 ? "mp4" : "clip");
  }

  function renderResult(job) {
    showProgress(false);
    var clips = job.clips || [];
    if (clips.length < 2) { setError("no before/after pair returned"); return; }
    var before = clips[0], after = clips[1];
    renderClip("up-before-player", "up-before-download", before, "original clip");
    renderClip("up-after-player", "up-after-download", after, "upscaled clip");
    var meta = job.meta || {};
    $("up-result-meta").textContent =
      (meta.processed_frames || after.frames) + " frame(s) · " +
      (meta.clip ? meta.clip.width + "×" + meta.clip.height + " · " : "") +
      Math.round(after.seconds) + " s · " + after.fps + " fps · " + after.mime;
    var notes = [];
    if (meta.audio_note) { notes.push(meta.audio_note.charAt(0).toUpperCase() + meta.audio_note.slice(1) + "."); }
    if (meta.size_note) { notes.push(meta.size_note); }
    if (meta.truncate_note) { notes.push(meta.truncate_note); }
    if (meta.enhance_applied && meta.enhance_applied.length) {
      notes.push("Enhanced: " + meta.enhance_applied.join(", ") + ".");
    }
    $("up-notes").textContent = notes.join(" ");
    showResult(true);
  }

  // ---- wiring --------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", function () {
    if (!$("vs-upscale-panel")) { return; }
    loadCaps();
    wireDropzone("up-clip-drop", "up-clip-input", "up-clip-hint", function (url) { clipDataUrl = url; });
    $("up-upscale").addEventListener("click", upscale);
    $("up-enhance").addEventListener("change", function () {
      $("up-enhance-options").classList.toggle("vs-hidden", !$("up-enhance").checked);
    });
    $("up-enhance-sharpen").addEventListener("input", function () {
      $("up-enhance-sharpen-value").textContent = $("up-enhance-sharpen").value;
    });
  });
})();
