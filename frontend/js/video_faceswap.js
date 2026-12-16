/*
 * video_faceswap.js -- Video Studio Face Swap pane (Task 7.2: per-frame ReActor).
 *
 * Plain JS, no framework/build (same convention as every other page). Drives the
 * Face Swap panel (#vs-faceswap-panel), which video_studio.js shows when the
 * "Face Swap" mode tab is active. Talks to /api/video_studio/faceswap/*:
 *   GET  /faceswap/caps               hard caps + the honest expectation copy
 *   POST /faceswap                    face + clip -> a pollable per-frame job
 *   GET  /faceswap/job/{id}           poll per-frame progress + ETA + the clip
 *   GET  /faceswap/result/{id}/{name} the swapped clip download (mp4 / webp)
 *
 * A source face + a short target clip -> the face swapped onto the subject on
 * every frame, with the ORIGINAL AUDIO kept. Base-independent (no Flux base
 * loaded). The pane shows the caps + expectation UP FRONT, per-frame progress
 * with an ETA, and an honest note about audio + any length truncation.
 */

(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var BASE = "/api/video_studio/faceswap";
  var faceDataUrl = null;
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
      $("fs-expectation").firstChild.textContent = caps.expectation + " ";
      $("fs-caps").textContent =
        "Caps: up to " + caps.max_seconds + "s (≤ " + caps.max_frames +
        " frames), long edge ≤ " + caps.max_edge + " px · ReActor + InsightFace, " +
        "base-independent (est ≈ " + caps.est_peak_vram_gb + " GB, margin " +
        caps.vram_margin_gb + " GB under 16 GB — no diffusion base loads).";
      if (!body.capability.available) {
        $("fs-swap").disabled = true;
        $("fs-error").textContent = body.capability.reason;
        $("fs-error").classList.remove("vs-hidden");
      }
    }).catch(function (err) {
      $("fs-expectation").firstChild.textContent = "Could not load caps: " + err.message + " ";
    });
  }

  // ---- dropzones -----------------------------------------------------------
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

  // ---- swap + poll ---------------------------------------------------------
  function showProgress(show) { $("fs-progress").classList.toggle("show", show); }
  function showResult(show) { $("fs-result").classList.toggle("show", show); }
  function setError(msg) {
    if (msg) { $("fs-error").textContent = msg; $("fs-error").classList.remove("vs-hidden"); }
    else { $("fs-error").classList.add("vs-hidden"); }
  }

  function swap() {
    setError(null);
    showResult(false);
    if (!faceDataUrl) { setError("Choose a source face."); return; }
    if (!clipDataUrl) { setError("Choose a target clip."); return; }

    var payload = {
      source_image: faceDataUrl,
      clip: clipDataUrl,
      restore: $("fs-restore").checked,
    };

    $("fs-swap").disabled = true;
    showProgress(true);
    $("fs-bar-fill").style.width = "0%";
    $("fs-phase").textContent = "Submitting…";
    $("fs-eta").textContent = "";

    postJSON(BASE, payload).then(function (job) {
      poll(job.id);
    }).catch(function (err) {
      $("fs-swap").disabled = false;
      showProgress(false);
      setError(err.message);
    });
  }

  function poll(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    window.OfflineAI.showCancel($("fs-progress"), jobId);
    pollTimer = setInterval(function () {
      getJSON(BASE + "/job/" + encodeURIComponent(jobId)).then(function (job) {
        $("fs-bar-fill").style.width = Math.round((job.progress || 0) * 100) + "%";
        $("fs-phase").textContent = job.phase || "Working…";
        if (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status === "running") {
          $("fs-eta").textContent = "~" + Math.ceil(job.eta_seconds) + "s left" +
            (job.step ? " (frame " + job.step + "/" + job.total_steps + ")" : "");
        } else {
          $("fs-eta").textContent = "";
        }
        if (job.meta && job.meta.vram_margin_gb !== undefined) {
          $("fs-vram").textContent = "Peak VRAM est ≈ " + job.meta.est_peak_vram_gb +
            " GB (margin " + job.meta.vram_margin_gb + " GB under 16 GB) — base-independent, " +
            "no Flux base loaded.";
        }
        if (job.status === "complete") { finishPoll(); renderResult(job); }
        else if (job.status === "error") { finishPoll(); showProgress(false); setError(job.error || "the swap failed"); }
        else if (job.status === "cancelled") { finishPoll(); showProgress(false); setError(job.error || "cancelled"); }
      }).catch(function (err) {
        finishPoll(); showProgress(false); setError(err.message);
      });
    }, 700);
  }

  function finishPoll() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    $("fs-swap").disabled = false;
  }

  function renderResult(job) {
    showProgress(false);
    var clip = (job.clips && job.clips[0]) || null;
    if (!clip) { setError("no clip returned"); return; }
    var player = $("fs-player");
    player.innerHTML = "";
    var el;
    if (clip.mime.indexOf("video/") === 0) {
      el = document.createElement("video");
      el.src = clip.data_url;
      el.controls = true; el.autoplay = true; el.loop = true; el.muted = true;
    } else {
      el = document.createElement("img");
      el.src = clip.data_url;
      el.alt = "swapped clip";
    }
    player.appendChild(el);
    var dl = $("fs-download");
    dl.href = clip.download_url;
    dl.setAttribute("download", clip.download_name || clip.filename);
    dl.textContent = "Download " + (clip.mime.indexOf("video/") === 0 ? "mp4" : "clip");
    var meta = job.meta || {};
    $("fs-result-meta").textContent =
      (meta.processed_frames || clip.frames) + " frame(s) swapped · " +
      Math.round(clip.seconds) + "s · " + clip.fps + " fps · " + clip.mime;
    var notes = [];
    if (meta.audio_note) { notes.push(meta.audio_note.charAt(0).toUpperCase() + meta.audio_note.slice(1) + "."); }
    if (meta.truncate_note) { notes.push(meta.truncate_note); }
    notes.push(meta.restored ? "GFPGAN restore applied per frame." : "GFPGAN restore off.");
    $("fs-notes").textContent = notes.join(" ");
    showResult(true);
  }

  // ---- wiring --------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", function () {
    if (!$("vs-faceswap-panel")) { return; }
    loadCaps();
    wireDropzone("fs-face-drop", "fs-face-input", "fs-face-hint", function (url) { faceDataUrl = url; });
    wireDropzone("fs-clip-drop", "fs-clip-input", "fs-clip-hint", function (url) { clipDataUrl = url; });
    $("fs-swap").addEventListener("click", swap);
  });
})();
