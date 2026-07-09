/*
 * atelier_dance_coach.js -- the Dance Coach sub-module view (Task 6.6).
 *
 * Drives the #view-dance_coach section of frontend/pages/atelier.html against
 * backend/products/atelier/dance_coach/service.py:
 *
 *   Reference   POST /reference/demo | /reference/upload | /reference/mimicmotion
 *   Attempt     POST /attempt  (DTW score + per-limb feedback + skeleton overlay)
 *   Music       POST /music    (ACE-Step practice-beat presets)
 *   Instruction POST /chat     (SSE VLM text guidance, KB-grounded)
 *
 * The whole pick-reference -> attempt -> score loop is demoable in the sandbox
 * with a synthetic demo movement (no camera/MediaPipe needed): the backend
 * recovers the skeleton from the demo clips' markers. Real webcam/video tracking
 * runs on the production machine (MediaPipe). Honest framing throughout: an
 * objective mirror, not a judge of artistry.
 *
 * Each Atelier sub-module is its OWN product-scope; switching away wipes this
 * one's session server-side, so this view resets on the "atelier:switch" event.
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/dance_coach";
  const POLL_INTERVAL_MS = 500;

  // ---- fetch helpers -----------------------------------------------------
  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
        else if (body.detail && body.detail.message) detail = body.detail.message;
      } catch (err) {
        /* keep statusText */
      }
      throw new Error(detail);
    }
    return response.json();
  }
  function postJSON(path, body) {
    return requestJSON(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }
  const api = {
    config: () => requestJSON(`${BASE}/config`),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
    references: () => requestJSON(`${BASE}/references`),
    reference: (id) => requestJSON(`${BASE}/reference/${encodeURIComponent(id)}`),
    deleteReference: (id) => requestJSON(`${BASE}/reference/${encodeURIComponent(id)}`, { method: "DELETE" }),
    demoReference: (movement) => postJSON(`${BASE}/reference/demo`, { movement }),
    uploadReference: (clip, name) => postJSON(`${BASE}/reference/upload`, { clip, name }),
    mimicReference: (movement) => postJSON(`${BASE}/reference/mimicmotion`, { movement }),
    attempt: (body) => postJSON(`${BASE}/attempt`, body),
    music: (body) => postJSON(`${BASE}/music`, body),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null;
  let initialized = false;
  let activeReferenceId = null;
  let activeReference = null;
  let refRecorder = null;
  let attRecorder = null;

  // ---- DOM helpers -------------------------------------------------------
  function $(id) {
    return document.getElementById(id);
  }
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }
  function showError(id, message) {
    const node = $(id);
    if (!node) return;
    node.textContent = message || "";
    node.hidden = !message;
  }
  function fillSelect(sel, options, selected) {
    if (!sel) return;
    sel.innerHTML = "";
    options.forEach((o) => {
      const opt = el("option", null, o.label);
      opt.value = o.value;
      sel.appendChild(opt);
    });
    if (selected != null) sel.value = selected;
  }
  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("could not read the file"));
      reader.readAsDataURL(file);
    });
  }
  function triggerDownload(anchor, payload) {
    anchor.href = payload.data_url;
    anchor.download = payload.filename;
    anchor.hidden = false;
  }

  // ---- job polling -------------------------------------------------------
  function pollJob(jobId, ids, onDone, onError) {
    const fillEl = ids.fillId ? $(ids.fillId) : null;
    const phaseEl = ids.phaseId ? $(ids.phaseId) : null;
    const progressEl = ids.progressId ? $(ids.progressId) : null;
    if (progressEl) progressEl.hidden = false;
    function finish(fn) {
      if (progressEl) progressEl.hidden = true;
      fn();
    }
    function tick() {
      api
        .job(jobId)
        .then((job) => {
          if (phaseEl) phaseEl.textContent = job.phase || "Working…";
          if (fillEl) fillEl.style.width = Math.round((job.progress || 0) * 100) + "%";
          if (job.status === "complete") finish(() => onDone(job));
          else if (job.status === "error") finish(() => onError(job.error || "the job failed"));
          else setTimeout(tick, POLL_INTERVAL_MS);
        })
        .catch((err) => finish(() => onError(err.message)));
    }
    tick();
  }

  // =======================================================================
  // Config
  // =======================================================================
  async function loadConfig() {
    cfg = await api.config();
    fillSelect(
      $("dc-demo-movement"),
      cfg.demo_movements.map((m) => ({ value: m.id, label: m.name })),
      cfg.default_demo_movement
    );
    fillSelect(
      $("dc-music-preset"),
      cfg.music_presets.map((m) => ({ value: m.id, label: m.name })),
      cfg.default_music_preset
    );
    const bounds = cfg.music_bounds || {};
    const dur = $("dc-music-duration");
    if (dur) {
      dur.min = bounds.min_s || 5;
      dur.max = bounds.max_s || 180;
      dur.value = bounds.default_s || 30;
    }
    if ($("dc-honest-note")) $("dc-honest-note").textContent = cfg.honest_note || "";
    if ($("dc-pose-note")) {
      $("dc-pose-note").textContent =
        cfg.pose_backend === "mock" ? cfg.mock_pose_note || "" : "";
    }
    // MimicMotion capability gate.
    const mimic = cfg.mimicmotion || {};
    const mimicBtn = $("dc-mimic-ref-btn");
    if (mimicBtn) mimicBtn.disabled = !mimic.available;
    if ($("dc-mimic-note")) $("dc-mimic-note").textContent = mimic.reason || "";
  }

  // =======================================================================
  // References
  // =======================================================================
  async function refreshReferences() {
    const data = await api.references();
    const list = $("dc-ref-list");
    const empty = $("dc-refs-empty");
    list.innerHTML = "";
    if (!data.references.length) {
      if (empty) empty.hidden = false;
      return;
    }
    if (empty) empty.hidden = true;
    data.references.forEach((ref) => {
      const li = el("li", "lt-course-item");
      const title = el("span", "lt-course-name", `${ref.name} (${ref.source})`);
      const meta = el(
        "span",
        "studio-note",
        `${ref.summary.frames || 0} frames · ${(ref.summary.duration_s || 0).toFixed(1)}s`
      );
      const useBtn = el("button", "hub-secondary", ref.id === activeReferenceId ? "Selected" : "Select");
      useBtn.type = "button";
      useBtn.disabled = ref.id === activeReferenceId;
      useBtn.addEventListener("click", () => selectReference(ref.id));
      const delBtn = el("button", "hub-secondary", "Delete");
      delBtn.type = "button";
      delBtn.addEventListener("click", () => {
        api.deleteReference(ref.id).then(() => {
          if (ref.id === activeReferenceId) {
            activeReferenceId = null;
            activeReference = null;
            renderActiveReference();
          }
          refreshReferences();
        });
      });
      li.appendChild(title);
      li.appendChild(meta);
      li.appendChild(useBtn);
      li.appendChild(delBtn);
      list.appendChild(li);
    });
  }

  async function selectReference(id) {
    activeReferenceId = id;
    try {
      activeReference = await api.reference(id);
    } catch (err) {
      activeReference = null;
    }
    renderActiveReference();
    refreshReferences();
  }

  function renderActiveReference() {
    const box = $("dc-ref-active");
    const hint = $("dc-attempt-hint");
    const demoRow = $("dc-demo-attempt-row");
    if (!activeReference) {
      if (box) box.hidden = true;
      if (hint) hint.textContent = "Select a reference above first.";
      if (demoRow) demoRow.hidden = true;
      return;
    }
    if (box) box.hidden = false;
    $("dc-ref-active-label").textContent = `Reference: ${activeReference.name}`;
    if (activeReference.clip) $("dc-ref-active-clip").src = activeReference.clip.data_url;
    if (hint) {
      hint.textContent = activeReference.movement
        ? "Try a synthetic demo attempt, or upload/record your own."
        : "Upload or record your attempt to score it against this reference.";
    }
    if (demoRow) demoRow.hidden = !activeReference.movement;
  }

  function onReferenceReady(job) {
    const ref = job.result.reference;
    refreshReferences().then(() => selectReference(ref.id));
  }

  function wireReferences() {
    $("dc-demo-ref-btn").addEventListener("click", () => {
      showError("dc-ref-error", "");
      const movement = $("dc-demo-movement").value;
      api
        .demoReference(movement)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "dc-ref-progress", fillId: "dc-ref-fill", phaseId: "dc-ref-phase" },
            onReferenceReady,
            (msg) => showError("dc-ref-error", msg)
          )
        )
        .catch((err) => showError("dc-ref-error", err.message));
    });

    $("dc-mimic-ref-btn").addEventListener("click", () => {
      showError("dc-ref-error", "");
      const movement = $("dc-demo-movement").value;
      api
        .mimicReference(movement)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "dc-ref-progress", fillId: "dc-ref-fill", phaseId: "dc-ref-phase" },
            onReferenceReady,
            (msg) => showError("dc-ref-error", msg)
          )
        )
        .catch((err) => showError("dc-ref-error", err.message));
    });

    $("dc-ref-upload-btn").addEventListener("click", () => {
      showError("dc-ref-error", "");
      const file = $("dc-ref-file").files[0];
      if (!file) {
        showError("dc-ref-error", "choose a reference video first");
        return;
      }
      fileToDataUrl(file)
        .then((clip) => api.uploadReference(clip, file.name))
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "dc-ref-progress", fillId: "dc-ref-fill", phaseId: "dc-ref-phase" },
            onReferenceReady,
            (msg) => showError("dc-ref-error", msg)
          )
        )
        .catch((err) => showError("dc-ref-error", err.message));
    });

    $("dc-ref-record-btn").addEventListener("click", () => {
      showError("dc-ref-error", "");
      const clip = refRecorder && refRecorder.getClip();
      if (!clip) {
        showError("dc-ref-error", "record a clip first");
        return;
      }
      api
        .uploadReference(clip.dataUrl, "Recorded reference")
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "dc-ref-progress", fillId: "dc-ref-fill", phaseId: "dc-ref-phase" },
            onReferenceReady,
            (msg) => showError("dc-ref-error", msg)
          )
        )
        .catch((err) => showError("dc-ref-error", err.message));
    });
  }

  // =======================================================================
  // Attempt -> score
  // =======================================================================
  function submitAttempt(body) {
    showError("dc-att-error", "");
    if (!activeReferenceId) {
      showError("dc-att-error", "select a reference first");
      return;
    }
    body.reference_id = activeReferenceId;
    api
      .attempt(body)
      .then((job) =>
        pollJob(
          job.id,
          { progressId: "dc-att-progress", fillId: "dc-att-fill", phaseId: "dc-att-phase" },
          renderResult,
          (msg) => showError("dc-att-error", msg)
        )
      )
      .catch((err) => showError("dc-att-error", err.message));
  }

  function wireAttempt() {
    $("dc-demo-good-btn").addEventListener("click", () =>
      submitAttempt({ demo: { quality: "good" } })
    );
    $("dc-demo-off-btn").addEventListener("click", () =>
      submitAttempt({ demo: { quality: "off" } })
    );
    $("dc-att-upload-btn").addEventListener("click", () => {
      const file = $("dc-att-file").files[0];
      if (!file) {
        showError("dc-att-error", "choose an attempt video first");
        return;
      }
      fileToDataUrl(file).then((clip) => submitAttempt({ clip }));
    });
    $("dc-att-record-btn").addEventListener("click", () => {
      const clip = attRecorder && attRecorder.getClip();
      if (!clip) {
        showError("dc-att-error", "record a clip first");
        return;
      }
      submitAttempt({ clip: clip.dataUrl });
    });
  }

  function renderResult(job) {
    const res = job.result;
    const rep = res.report;
    $("dc-result").hidden = false;
    $("dc-score").textContent = `Match score: ${Math.round(rep.score)} / 100`;
    $("dc-summary").textContent = rep.summary || "";
    $("dc-result-note").textContent = rep.honest_note || "";

    // Per-limb table (worst-first, as ranked server-side).
    const table = $("dc-limb-table");
    table.innerHTML = "";
    const head = el("div", "studio-note", "Per-limb feedback:");
    table.appendChild(head);
    const ul = el("ul", "lt-course-list");
    rep.limbs.forEach((limb) => {
      const li = el("li", "lt-course-item");
      const badge = limb.flagged ? "⚠️ " : "✓ ";
      li.appendChild(el("span", "lt-course-name", `${badge}${limb.guidance}`));
      li.appendChild(
        el(
          "span",
          "studio-note",
          `position Δ ${limb.position_delta.toFixed(2)} · timing ${
            limb.lag_s > 0 ? "+" : ""
          }${limb.lag_s.toFixed(2)}s`
        )
      );
      ul.appendChild(li);
    });
    table.appendChild(ul);

    if (res.overlay) {
      $("dc-overlay").src = res.overlay.data_url;
      triggerDownload($("dc-overlay-download"), res.overlay);
    }
    if (res.attempt_clip) $("dc-attempt-clip").src = res.attempt_clip.data_url;
    $("dc-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // =======================================================================
  // Practice music
  // =======================================================================
  function wireMusic() {
    $("dc-music-form").addEventListener("submit", (e) => {
      e.preventDefault();
      showError("dc-music-error", "");
      $("dc-music-result").hidden = true;
      const body = {
        preset: $("dc-music-preset").value,
        duration_s: parseFloat($("dc-music-duration").value) || undefined,
      };
      $("dc-music-btn").disabled = true;
      api
        .music(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "dc-music-progress", fillId: "dc-music-fill", phaseId: "dc-music-phase" },
            (done) => {
              $("dc-music-btn").disabled = false;
              const song = done.result.song;
              $("dc-music-audio").src = song.data_url;
              triggerDownload($("dc-music-download"), song);
              $("dc-music-result").hidden = false;
            },
            (msg) => {
              $("dc-music-btn").disabled = false;
              showError("dc-music-error", msg);
            }
          )
        )
        .catch((err) => {
          $("dc-music-btn").disabled = false;
          showError("dc-music-error", err.message);
        });
    });
  }

  // =======================================================================
  // Instruction chat (SSE)
  // =======================================================================
  function wireChat() {
    $("dc-chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("dc-chat-input");
      const message = input.value.trim();
      if (!message) return;
      input.value = "";
      const log = $("dc-chat-log");
      log.appendChild(el("p", "wed-chat-user", message));
      const bubble = el("p", "wed-chat-bot", "…");
      log.appendChild(bubble);
      log.scrollTop = log.scrollHeight;
      streamChat(message, bubble).catch((err) => {
        bubble.textContent = `Error: ${err.message}`;
      });
    });
  }

  async function streamChat(message, bubble) {
    const resp = await fetch(`${BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    if (!resp.ok || !resp.body) {
      let detail = resp.statusText;
      try {
        detail = (await resp.json()).detail || detail;
      } catch (e) {
        /* keep */
      }
      throw new Error(detail);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let acc = "";
    bubble.textContent = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const event = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const line = event.replace(/^data: ?/, "").trim();
        if (!line || line === "[DONE]") continue;
        try {
          const obj = JSON.parse(line);
          if (obj.token) {
            acc += obj.token;
            bubble.textContent = acc;
          } else if (obj.error) {
            bubble.textContent = `Error: ${obj.error}`;
          } else if (obj.sources) {
            showSources(obj.sources);
          }
        } catch (e) {
          /* ignore partial */
        }
      }
      $("dc-chat-log").scrollTop = $("dc-chat-log").scrollHeight;
    }
  }

  function showSources(sources) {
    const node = $("dc-chat-sources");
    if (!node || !sources || !sources.length) return;
    node.textContent = "Grounded on: " + sources.map((s) => s.name || s).join(", ");
    node.hidden = false;
  }

  // =======================================================================
  // Webcam video recorder (small inline component)
  // =======================================================================
  function createVideoRecorder(container, onChange) {
    if (!container) return null;
    container.innerHTML = "";
    container.classList.add("recorder");
    const btn = el("button", "hub-secondary", "Record video");
    btn.type = "button";
    const timer = el("span", "recorder-timer", "");
    timer.hidden = true;
    const errorEl = el("p", "hub-error", "");
    errorEl.hidden = true;
    const preview = el("video");
    preview.controls = true;
    preview.hidden = true;
    preview.style.maxWidth = "240px";
    container.appendChild(btn);
    container.appendChild(timer);
    container.appendChild(errorEl);
    container.appendChild(preview);

    let stream = null;
    let recorder = null;
    let chunks = [];
    let clip = null;
    let seconds = 0;
    let ticker = null;

    function stopStream() {
      if (ticker) {
        clearInterval(ticker);
        ticker = null;
      }
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      timer.hidden = true;
    }
    function fail(msg) {
      errorEl.textContent = msg;
      errorEl.hidden = false;
      btn.disabled = false;
      btn.textContent = "Record video";
    }
    btn.addEventListener("click", () => {
      if (recorder && recorder.state === "recording") {
        recorder.stop();
        return;
      }
      errorEl.hidden = true;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !global.MediaRecorder) {
        fail("This browser cannot record video — use Upload instead.");
        return;
      }
      navigator.mediaDevices
        .getUserMedia({ video: true, audio: false })
        .then((s) => {
          stream = s;
          chunks = [];
          try {
            recorder = new MediaRecorder(s, { mimeType: "video/webm" });
          } catch (e) {
            recorder = new MediaRecorder(s);
          }
          recorder.addEventListener("dataavailable", (ev) => {
            if (ev.data && ev.data.size > 0) chunks.push(ev.data);
          });
          recorder.addEventListener("stop", () => {
            const blob = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
            stopStream();
            btn.textContent = "Re-record";
            btn.disabled = false;
            const reader = new FileReader();
            reader.onload = () => {
              clip = { dataUrl: reader.result, mimeType: blob.type };
              preview.src = URL.createObjectURL(blob);
              preview.hidden = false;
              if (onChange) onChange(clip);
            };
            reader.readAsDataURL(blob);
          });
          recorder.start();
          btn.textContent = "Stop";
          seconds = 0;
          timer.hidden = false;
          timer.textContent = "● 0s";
          ticker = setInterval(() => {
            seconds += 1;
            timer.textContent = "● " + seconds + "s";
            if (seconds >= 20) recorder.stop();
          }, 1000);
        })
        .catch((err) => fail("Could not access the camera: " + (err.message || err.name)));
    });

    return {
      getClip: () => clip,
      stopStream,
    };
  }

  // =======================================================================
  // Init + reset on sub-module switch
  // =======================================================================
  function resetView() {
    activeReferenceId = null;
    activeReference = null;
    ["dc-result", "dc-music-result", "dc-ref-active"].forEach((id) => {
      const node = $(id);
      if (node) node.hidden = true;
    });
    ["dc-ref-error", "dc-att-error", "dc-music-error", "dc-global-error"].forEach((id) =>
      showError(id, "")
    );
    const log = $("dc-chat-log");
    if (log) log.innerHTML = "";
    if ($("dc-chat-sources")) $("dc-chat-sources").hidden = true;
    renderActiveReference();
    if (refRecorder) refRecorder.stopStream();
    if (attRecorder) attRecorder.stopStream();
  }

  async function onOpen() {
    resetView();
    try {
      await loadConfig();
      await refreshReferences();
    } catch (err) {
      showError("dc-global-error", `could not load Dance Coach: ${err.message}`);
    }
  }

  function init() {
    if (initialized) return;
    initialized = true;
    wireReferences();
    wireAttempt();
    wireMusic();
    wireChat();
    refRecorder = createVideoRecorder($("dc-ref-recorder"), () => {
      $("dc-ref-record-btn").disabled = false;
    });
    attRecorder = createVideoRecorder($("dc-att-recorder"), () => {
      $("dc-att-record-btn").disabled = false;
    });
  }

  document.addEventListener("atelier:switch", (e) => {
    if (e.detail && e.detail.module === "dance_coach") {
      init();
      onOpen();
    }
  });

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.danceCoach = { onOpen };
})(window);
