/*
 * atelier_acting_coach.js -- the Acting Coach sub-module view (Task 6.7).
 *
 * Drives the #view-acting_coach section of frontend/pages/atelier.html against
 * backend/products/atelier/acting_coach/service.py:
 *
 *   Script   POST /script/parse | /script/generate
 *   Scene    POST /scene/start ; GET /scene/{id}
 *   Cue      POST /scene/{id}/cue   (XTTS voices the other character's line)
 *   Say      POST /scene/{id}/say   (whisper advance + SER/FER + pacing signals)
 *   Skip     POST /scene/{id}/skip ; POST /scene/{id}/reset
 *
 * The whole script-setup -> run-through -> per-line feedback loop is demoable in
 * the sandbox: mock whisper cannot hear, so a "what you said" box supplies the
 * transcript for the fuzzy-match advance; the small SER/FER classifiers return
 * deterministic placeholder signals. Real emotion/expression accuracy + real
 * transcription run on the production machine. Honest framing throughout:
 * objective signals, not a judgment of "good acting."
 *
 * Each Atelier sub-module is its OWN product-scope; switching away wipes this
 * one's session server-side, so this view resets on the "atelier:switch" event.
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/acting_coach";
  const POLL_INTERVAL_MS = 400;

  // ---- fetch helpers -----------------------------------------------------
  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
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
      body: JSON.stringify(body || {}),
    });
  }

  const api = {
    config: () => requestJSON(`${BASE}/config`),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
    parse: (text, title) => postJSON(`${BASE}/script/parse`, { text, title }),
    generate: (body) => postJSON(`${BASE}/script/generate`, body),
    start: (body) => postJSON(`${BASE}/scene/start`, body),
    scene: (id) => requestJSON(`${BASE}/scene/${encodeURIComponent(id)}`),
    cue: (id) => postJSON(`${BASE}/scene/${encodeURIComponent(id)}/cue`),
    say: (id, body) => postJSON(`${BASE}/scene/${encodeURIComponent(id)}/say`, body),
    skip: (id) => postJSON(`${BASE}/scene/${encodeURIComponent(id)}/skip`),
    reset: (id) => postJSON(`${BASE}/scene/${encodeURIComponent(id)}/reset`),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null;
  let currentScript = null;
  let currentScene = null;
  let recorder = null;
  let camera = null;
  let initialized = false;

  // ---- small DOM helpers -------------------------------------------------
  function $(id) {
    return document.getElementById(id);
  }
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }
  function show(id, visible) {
    const node = $(id);
    if (node) node.hidden = !visible;
  }
  function showError(id, message) {
    const node = $(id);
    if (!node) return;
    if (message) {
      node.textContent = message;
      node.hidden = false;
    } else {
      node.hidden = true;
    }
  }
  function fillSelect(sel, options, selected) {
    if (!sel) return;
    sel.innerHTML = "";
    options.forEach((o) => {
      const opt = el("option", null, o.label);
      opt.value = o.value;
      if (o.value === selected) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  function pollJob(jobId, ids, onDone, onError) {
    const fillEl = ids.fillId ? $(ids.fillId) : null;
    const phaseEl = ids.phaseId ? $(ids.phaseId) : null;
    if (ids.progressId) show(ids.progressId, true);
    function stop() {
      if (ids.progressId) show(ids.progressId, false);
    }
    function tick() {
      api.job(jobId).then(
        (job) => {
          if (fillEl) fillEl.style.width = Math.round((job.progress || 0) * 100) + "%";
          if (phaseEl && job.phase) phaseEl.textContent = job.phase;
          if (job.status === "complete") {
            stop();
            onDone(job);
          } else if (job.status === "error") {
            stop();
            onError(new Error(job.error || "job failed"));
          } else {
            setTimeout(tick, POLL_INTERVAL_MS);
          }
        },
        (err) => {
          stop();
          onError(err);
        }
      );
    }
    tick();
  }

  // ---- config ------------------------------------------------------------
  async function loadConfig() {
    cfg = await api.config();
    const langs = Object.keys(cfg.languages).map((k) => ({ value: k, label: cfg.languages[k] }));
    fillSelect($("ac-gen-language"), langs, cfg.default_language);
    fillSelect($("ac-scene-language"), langs, cfg.default_language);
    fillSelect(
      $("ac-intent-emotion"),
      cfg.intent_emotions.map((e) => ({ value: e.id, label: e.label })),
      cfg.default_intent_emotion
    );
    fillSelect(
      $("ac-intent-pace"),
      cfg.intent_paces.map((p) => ({ value: p.id, label: p.label })),
      cfg.default_intent_pace
    );
    if ($("ac-honest-note")) $("ac-honest-note").textContent = cfg.honest_note;
    if ($("ac-feedback-note")) $("ac-feedback-note").textContent = cfg.honest_note;
    // Mock whisper can't hear -> show the "what you said" helper box.
    show("ac-mock-row", cfg.whisper_backend === "mock");
  }

  // ---- script setup ------------------------------------------------------
  function renderScriptPreview(script) {
    currentScript = script;
    $("ac-script-title").textContent = script.title;
    $("ac-script-meta").textContent = `${script.characters.join(", ")} — ${script.lines.length} line(s)`;
    const list = $("ac-script-lines");
    list.innerHTML = "";
    script.lines.forEach((ln) => {
      const li = el("li", "lt-course-item");
      li.appendChild(el("strong", null, `${ln.character}: `));
      li.appendChild(document.createTextNode(ln.text));
      list.appendChild(li);
    });
    show("ac-script-preview", true);
    buildSceneSetup(script);
  }

  async function doParse() {
    showError("ac-parse-error", "");
    const text = $("ac-paste-text").value.trim();
    if (!text) {
      showError("ac-parse-error", "Paste a script first.");
      return;
    }
    try {
      const res = await api.parse(text, $("ac-paste-title").value.trim());
      renderScriptPreview(res.script);
    } catch (err) {
      showError("ac-parse-error", err.message || String(err));
    }
  }

  function doGenerate(event) {
    event.preventDefault();
    showError("ac-gen-error", "");
    const body = {
      premise: $("ac-gen-premise").value.trim(),
      user_character: $("ac-gen-user").value.trim() || "ME",
      other_character: $("ac-gen-other").value.trim() || "PARTNER",
      n_lines: parseInt($("ac-gen-lines").value, 10) || cfg.gen_bounds.default_lines,
      language: $("ac-gen-language").value,
    };
    if (!body.premise) {
      showError("ac-gen-error", "Describe a premise first.");
      return;
    }
    $("ac-gen-btn").disabled = true;
    api.generate(body).then(
      (job) => {
        pollJob(
          job.id,
          { fillId: "ac-gen-fill", phaseId: "ac-gen-phase", progressId: "ac-gen-progress" },
          (done) => {
            $("ac-gen-btn").disabled = false;
            renderScriptPreview(done.result.script);
          },
          (err) => {
            $("ac-gen-btn").disabled = false;
            showError("ac-gen-error", err.message || String(err));
          }
        );
      },
      (err) => {
        $("ac-gen-btn").disabled = false;
        showError("ac-gen-error", err.message || String(err));
      }
    );
  }

  // ---- scene setup -------------------------------------------------------
  function buildSceneSetup(script) {
    fillSelect(
      $("ac-user-character"),
      script.characters.map((c) => ({ value: c, label: c })),
      script.characters[script.characters.length - 1] // default: last speaker (often "you")
    );
    rebuildVoiceMap();
    $("ac-user-character").onchange = rebuildVoiceMap;
    show("ac-scene-setup", true);
  }

  function rebuildVoiceMap() {
    const user = $("ac-user-character").value;
    const box = $("ac-voice-map");
    box.innerHTML = "";
    currentScript.characters
      .filter((c) => c !== user)
      .forEach((character, i) => {
        const row = el("div", "ppt-form-row");
        const label = el("label", null, `${character} `);
        const sel = el("select");
        sel.dataset.character = character;
        sel.className = "ac-voice-select";
        cfg.voices.forEach((v) => {
          const opt = el("option", null, v.name);
          opt.value = v.id;
          sel.appendChild(opt);
        });
        // spread the default voices around so partners sound different
        sel.selectedIndex = Math.min(i + 1, cfg.voices.length - 1);
        label.appendChild(sel);
        row.appendChild(label);
        box.appendChild(row);
      });
  }

  function collectVoices() {
    const voices = {};
    document.querySelectorAll(".ac-voice-select").forEach((sel) => {
      voices[sel.dataset.character] = sel.value;
    });
    return voices;
  }

  async function startScene() {
    showError("ac-scene-error", "");
    const cameraOn = $("ac-camera-enable").checked;
    try {
      const res = await api.start({
        script_id: currentScript.id,
        user_character: $("ac-user-character").value,
        voices: collectVoices(),
        language: $("ac-scene-language").value,
        camera_enabled: cameraOn,
      });
      currentScene = res.scene;
      $("ac-feedback-list").innerHTML = "";
      show("ac-runthrough", true);
      show("ac-feedback-panel", true);
      renderTurn();
    } catch (err) {
      showError("ac-scene-error", err.message || String(err));
    }
  }

  // ---- run-through -------------------------------------------------------
  function renderTurn() {
    const scene = currentScene;
    $("ac-progress-label").textContent = scene.done
      ? `Scene complete — ${scene.line_count} line(s)`
      : `Line ${scene.cursor + 1} of ${scene.line_count}`;
    show("ac-cue-panel", false);
    show("ac-user-panel", false);
    show("ac-done-panel", false);
    showError("ac-say-error", "");
    show("ac-match-result", false);

    if (scene.done) {
      show("ac-done-panel", true);
      return;
    }
    const cur = scene.current;
    if (cur.kind === "cue") {
      $("ac-cue-speaker").textContent = `${cur.character} — voice: ${cur.voice ? cur.voice.name : "default"}`;
      $("ac-cue-text").textContent = `“${cur.text}”`;
      $("ac-cue-audio").hidden = true;
      show("ac-cue-next", false);
      show("ac-cue-panel", true);
    } else {
      $("ac-user-character-label").textContent = cur.character;
      $("ac-user-expected").textContent = `“${cur.text}”`;
      if (recorder) recorder.reset();
      if (cur.intent) {
        if (cur.intent.emotion) $("ac-intent-emotion").value = cur.intent.emotion;
        if (cur.intent.pace) $("ac-intent-pace").value = cur.intent.pace;
      }
      if ($("ac-mock-text")) $("ac-mock-text").value = "";
      show("ac-user-panel", true);
    }
  }

  function refreshScene(scene) {
    currentScene = scene;
    renderTurn();
  }

  function doCue() {
    $("ac-cue-play").disabled = true;
    api.cue(currentScene.id).then(
      (job) => {
        pollJob(
          job.id,
          {},
          (done) => {
            $("ac-cue-play").disabled = false;
            const audio = $("ac-cue-audio");
            audio.src = done.result.audio.data_url;
            audio.hidden = false;
            audio.play().catch(() => {});
            // Advance once the cue has been heard.
            const next = $("ac-cue-next");
            next.hidden = false;
            next.onclick = () => refreshScene(done.result.scene);
            audio.onended = () => refreshScene(done.result.scene);
          },
          (err) => {
            $("ac-cue-play").disabled = false;
            showError("ac-say-error", err.message || String(err));
          }
        );
      },
      (err) => {
        $("ac-cue-play").disabled = false;
        showError("ac-say-error", err.message || String(err));
      }
    );
  }

  function doSay() {
    showError("ac-say-error", "");
    const clip = recorder && recorder.getClip();
    const mockText = $("ac-mock-text") ? $("ac-mock-text").value.trim() : "";
    if (!clip) {
      showError("ac-say-error", "Record your line first.");
      return;
    }
    const body = {
      audio: clip.dataUrl,
      intended_emotion: $("ac-intent-emotion").value,
      intended_pace: $("ac-intent-pace").value,
    };
    if (mockText) body.mock_spoken_text = mockText;
    if (currentScene.camera_enabled && camera) {
      const frame = camera.capture();
      if (frame) body.camera_frame = frame;
    }
    $("ac-say-btn").disabled = true;
    api.say(currentScene.id, body).then(
      (job) => {
        pollJob(
          job.id,
          { fillId: "ac-say-fill", phaseId: "ac-say-phase", progressId: "ac-say-progress" },
          (done) => {
            $("ac-say-btn").disabled = false;
            const res = done.result;
            const m = res.match;
            const msg = res.advanced
              ? `Advanced (match ${(m.ratio * 100).toFixed(0)}%).`
              : `Not a close match (${(m.ratio * 100).toFixed(0)}%) — try again or skip.`;
            const result = $("ac-match-result");
            result.textContent = msg;
            result.hidden = false;
            addFeedbackCard(res.line, res.feedback);
            refreshScene(res.scene);
          },
          (err) => {
            $("ac-say-btn").disabled = false;
            showError("ac-say-error", err.message || String(err));
          }
        );
      },
      (err) => {
        $("ac-say-btn").disabled = false;
        showError("ac-say-error", err.message || String(err));
      }
    );
  }

  function doSkip() {
    api.skip(currentScene.id).then(
      (res) => refreshScene(res.scene),
      (err) => showError("ac-say-error", err.message || String(err))
    );
  }

  function doReset() {
    api.reset(currentScene.id).then(
      (res) => {
        $("ac-feedback-list").innerHTML = "";
        refreshScene(res.scene);
      },
      (err) => showError("ac-say-error", err.message || String(err))
    );
  }

  // ---- feedback panel ----------------------------------------------------
  function addFeedbackCard(line, feedback) {
    const card = el("div", "ppt-render-panel");
    card.appendChild(el("h4", null, `Line ${line.index + 1} — ${line.character}`));
    card.appendChild(el("p", "studio-note", `“${line.text}”`));
    const ul = el("ul", "lt-course-list");
    feedback.signals.forEach((s) => ul.appendChild(el("li", "lt-course-item", s)));
    card.appendChild(ul);
    card.appendChild(el("p", "lt-honest-note", feedback.note));
    const list = $("ac-feedback-list");
    list.insertBefore(card, list.firstChild);
  }

  // ---- camera capture (a webcam still for the FER signal) ----------------
  function createCamera(video) {
    let stream = null;
    function start() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
      navigator.mediaDevices.getUserMedia({ video: true }).then(
        (s) => {
          stream = s;
          video.srcObject = s;
          show("ac-camera-preview", true);
        },
        () => {
          /* denied -- the checkbox stays on but no frame will be captured */
        }
      );
    }
    function stop() {
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
      show("ac-camera-preview", false);
    }
    function capture() {
      if (!stream || !video.videoWidth) return null;
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      return canvas.toDataURL("image/png");
    }
    return { start, stop, capture };
  }

  // ---- lifecycle ---------------------------------------------------------
  function wire() {
    $("ac-parse-btn").addEventListener("click", doParse);
    $("ac-gen-form").addEventListener("submit", doGenerate);
    $("ac-start-btn").addEventListener("click", startScene);
    $("ac-cue-play").addEventListener("click", doCue);
    $("ac-say-btn").addEventListener("click", doSay);
    $("ac-skip-btn").addEventListener("click", doSkip);
    $("ac-reset-btn").addEventListener("click", doReset);
    $("ac-camera-enable").addEventListener("change", (e) => {
      if (e.target.checked) camera.start();
      else camera.stop();
    });
    recorder = global.OfflineAI.createAudioRecorder({
      container: "ac-recorder",
      maxSeconds: 30,
      hint: "Record your line, then Submit.",
    });
    camera = createCamera($("ac-camera-video"));
  }

  function resetView() {
    currentScript = null;
    currentScene = null;
    if (recorder) recorder.reset();
    if (camera) camera.stop();
    if ($("ac-camera-enable")) $("ac-camera-enable").checked = false;
    show("ac-script-preview", false);
    show("ac-scene-setup", false);
    show("ac-runthrough", false);
    show("ac-feedback-panel", false);
    ["ac-parse-error", "ac-gen-error", "ac-scene-error", "ac-say-error", "ac-global-error"].forEach(
      (id) => showError(id, "")
    );
    if ($("ac-feedback-list")) $("ac-feedback-list").innerHTML = "";
  }

  function init() {
    if (initialized) return;
    wire();
    initialized = true;
  }

  function onOpen() {
    resetView();
    loadConfig().catch((err) => showError("ac-global-error", err.message || String(err)));
  }

  document.addEventListener("atelier:switch", (e) => {
    if (e.detail && e.detail.module === "acting_coach") {
      init();
      onOpen();
    } else if (e.detail && e.detail.previous === "acting_coach") {
      if (camera) camera.stop();
      if (recorder) recorder.stopStream();
    }
  });

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.actingCoach = { onOpen };
})(window);
