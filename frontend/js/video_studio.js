/*
 * video_studio.js -- Video Studio generation UI (Task 7.1: Wan2.2 T2V/I2V/V2V).
 *
 * Plain JS, no framework/build (same convention as every other page). Talks to
 * the /api/video_studio/* endpoints:
 *   GET  /caps                     hard caps + the honest expectation copy
 *   POST /generate                 prompt/image/clip -> a pollable job
 *   GET  /job/{id}                 poll step progress + ETA + the clip
 *   GET  /result/{id}/{name}       the clip download (mp4 / animated webp)
 *
 * The page shows the caps + the "short clips, several minutes to render"
 * expectation line UP FRONT (fetched from /caps so the copy has one source of
 * truth), clamps its own inputs to the caps for a good UX (the server clamps
 * again -- it is the authority), and renders the result as a <video> (mp4) or
 * <img> (animated webp/gif) by the clip's mime, with a download button.
 */

(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var BASE = "/api/video_studio";
  var mode = "t2v";
  var imageDataUrl = null;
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
      $("vs-expectation").textContent = caps.expectation;
      $("vs-caps").textContent =
        "Caps: up to " + caps.max_seconds + "s at " + caps.fps + " fps, long edge ≤ " +
        caps.max_edge + " px · Wan2.2 TI2V-5B (GGUF Q8) runs alone (est ≈ " +
        caps.est_peak_vram_gb + " GB, margin " + caps.vram_margin_gb + " GB under 16 GB).";
      // Clamp the input widgets to the server caps.
      $("vs-seconds").max = caps.max_seconds;
      $("vs-steps").max = caps.max_frames ? Math.min(40, 40) : 40;
      if (caps.v2v_denoise) {
        $("vs-denoise").min = caps.v2v_denoise.min;
        $("vs-denoise").max = caps.v2v_denoise.max;
        $("vs-denoise").value = caps.v2v_denoise.default;
        $("vs-denoise-val").textContent = Number(caps.v2v_denoise.default).toFixed(2);
      }
      if (!body.capability.available) {
        $("vs-generate").disabled = true;
        $("vs-error").textContent = body.capability.reason;
        $("vs-error").classList.remove("vs-hidden");
      }
    }).catch(function (err) {
      $("vs-expectation").textContent = "Could not load caps: " + err.message;
    });
  }

  // ---- mode switching ------------------------------------------------------
  function setMode(next) {
    Array.prototype.forEach.call(document.querySelectorAll(".vs-mode-tab"), function (tab) {
      tab.classList.toggle("active", tab.dataset.mode === next);
    });
    // Face Swap (Task 7.2), Upscale (Task 7.3), and Style (Task 7.4) are separate
    // panels driven by their own JS files.
    var isFaceswap = next === "faceswap";
    var isUpscale = next === "upscale";
    var isStyle = next === "style";
    var isOther = isFaceswap || isUpscale || isStyle;
    $("vs-generate-panel").classList.toggle("vs-hidden", isOther);
    $("vs-faceswap-panel").classList.toggle("vs-hidden", !isFaceswap);
    $("vs-upscale-panel").classList.toggle("vs-hidden", !isUpscale);
    $("vs-style-panel").classList.toggle("vs-hidden", !isStyle);
    if (isOther) { return; }  // the generation form stays on its last video mode
    mode = next;
    $("vs-image-field").classList.toggle("vs-hidden", next !== "i2v");
    $("vs-clip-field").classList.toggle("vs-hidden", next !== "v2v");
    $("vs-denoise-field").classList.toggle("vs-hidden", next !== "v2v");
    var labels = { t2v: "Prompt", i2v: "Motion prompt (optional)", v2v: "Restyle prompt" };
    $("vs-prompt-label").textContent = labels[next] || "Prompt";
  }

  // ---- dropzones -----------------------------------------------------------
  function wireDropzone(dropId, inputId, hintId, accept, onPicked) {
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
        if (isVideo) { el.controls = true; }
        hint.appendChild(el);
      });
    }
  }

  // ---- generate + poll -----------------------------------------------------
  function showProgress(show) { $("vs-progress").classList.toggle("show", show); }
  function showResult(show) { $("vs-result").classList.toggle("show", show); }
  function setError(msg) {
    if (msg) { $("vs-error").textContent = msg; $("vs-error").classList.remove("vs-hidden"); }
    else { $("vs-error").classList.add("vs-hidden"); }
  }

  function generate() {
    setError(null);
    showResult(false);
    var prompt = $("vs-prompt").value.trim();
    if (mode === "i2v" && !imageDataUrl) { setError("Choose a source image for Image → Video."); return; }
    if (mode === "v2v" && !clipDataUrl) { setError("Choose a source clip for Video → Video."); return; }
    if (mode !== "i2v" && !prompt) { setError("Enter a prompt."); return; }

    var payload = {
      mode: mode,
      prompt: prompt,
      negative_prompt: $("vs-negative").value.trim() || null,
      seconds: parseFloat($("vs-seconds").value),
      edge: parseInt($("vs-edge").value, 10),
      steps: parseInt($("vs-steps").value, 10),
      seed: $("vs-seed").value ? parseInt($("vs-seed").value, 10) : null,
    };
    if (mode === "i2v") payload.image = imageDataUrl;
    if (mode === "v2v") { payload.clip = clipDataUrl; payload.denoise = parseFloat($("vs-denoise").value); }

    $("vs-generate").disabled = true;
    showProgress(true);
    $("vs-bar-fill").style.width = "0%";
    $("vs-phase").textContent = "Submitting…";
    $("vs-eta").textContent = "";

    postJSON(BASE + "/generate", payload).then(function (job) {
      poll(job.id);
    }).catch(function (err) {
      $("vs-generate").disabled = false;
      showProgress(false);
      setError(err.message);
    });
  }

  function poll(jobId) {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(function () {
      getJSON(BASE + "/job/" + encodeURIComponent(jobId)).then(function (job) {
        $("vs-bar-fill").style.width = Math.round((job.progress || 0) * 100) + "%";
        $("vs-phase").textContent = job.phase || "Working…";
        if (job.eta_seconds !== null && job.eta_seconds !== undefined && job.status === "running") {
          $("vs-eta").textContent = "~" + Math.ceil(job.eta_seconds) + "s left" +
            (job.step ? " (step " + job.step + "/" + job.total_steps + ")" : "");
        } else {
          $("vs-eta").textContent = "";
        }
        if (job.meta && job.meta.vram_margin_gb !== undefined) {
          $("vs-vram").textContent = "Peak VRAM est ≈ " + job.meta.est_peak_vram_gb +
            " GB (margin " + job.meta.vram_margin_gb + " GB under 16 GB); Wan holds the GPU exclusively.";
        }
        if (job.status === "complete") { finishPoll(); renderResult(job); }
        else if (job.status === "error") { finishPoll(); showProgress(false); setError(job.error || "the render failed"); }
        else if (job.status === "cancelled") { finishPoll(); showProgress(false); setError("cancelled"); }
      }).catch(function (err) {
        finishPoll(); showProgress(false); setError(err.message);
      });
    }, 700);
  }

  function finishPoll() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    $("vs-generate").disabled = false;
  }

  function renderResult(job) {
    showProgress(false);
    var clip = (job.clips && job.clips[0]) || null;
    if (!clip) { setError("no clip returned"); return; }
    var player = $("vs-player");
    player.innerHTML = "";
    var el;
    if (clip.mime.indexOf("video/") === 0) {
      el = document.createElement("video");
      el.src = clip.data_url;
      el.controls = true;
      el.autoplay = true;
      el.loop = true;
      el.muted = true;
    } else {
      el = document.createElement("img");
      el.src = clip.data_url;
      el.alt = "rendered clip";
    }
    player.appendChild(el);
    var dl = $("vs-download");
    dl.href = clip.download_url;
    dl.setAttribute("download", clip.download_name || clip.filename);
    dl.textContent = "Download " + (clip.mime.indexOf("video/") === 0 ? "mp4" : "clip");
    $("vs-result-meta").textContent =
      "~" + Math.round(clip.seconds) + "s · " + clip.fps + " fps · " +
      clip.frames + " frames · " + clip.mime;
    showResult(true);
  }

  // ---- wiring --------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", function () {
    loadCaps();
    Array.prototype.forEach.call(document.querySelectorAll(".vs-mode-tab"), function (tab) {
      tab.addEventListener("click", function () { setMode(tab.dataset.mode); });
    });
    $("vs-seconds").addEventListener("input", function () { $("vs-seconds-val").textContent = $("vs-seconds").value; });
    $("vs-denoise").addEventListener("input", function () { $("vs-denoise-val").textContent = Number($("vs-denoise").value).toFixed(2); });
    wireDropzone("vs-image-drop", "vs-image-input", "vs-image-hint", "image/*", function (url) { imageDataUrl = url; });
    wireDropzone("vs-clip-drop", "vs-clip-input", "vs-clip-hint", "video/*", function (url) { clipDataUrl = url; });
    $("vs-generate").addEventListener("click", generate);
    setMode("t2v");
  });
})();
