/*
 * audio_studio.js -- the Audio Studio page: five-tab shell (Task 5.1).
 *
 * Drives frontend/pages/audio_studio.html against
 * backend/products/audio_studio/service.py:
 *
 *   GET    /api/audio_studio/voices               -> {voices: [...]} (pure data)
 *   POST   /api/audio_studio/clone                 -> a VoiceInfo (saved instantly)
 *   DELETE /api/audio_studio/voices/{id}            -> {status}
 *   POST   /api/audio_studio/tts                    -> a JOB
 *   POST   /api/audio_studio/transcribe             -> a JOB
 *   GET    /api/audio_studio/voice_models          -> {voice_models: [...]} (pure data)
 *   POST   /api/audio_studio/convert                -> a JOB
 *   POST   /api/audio_studio/convert/train         -> a JOB
 *   POST   /api/audio_studio/music                  -> a JOB
 *   GET    /api/audio_studio/job/{id}              -> the SHARED poll every
 *                                                      tab's progress bar reads
 *
 * Every JOB is `{id, product_id, mode, status, progress, phase, audio,
 * transcript, error, meta}`. `status` is pending|running|complete|error|
 * cancelled; `audio` (when present) is `{filename, mime, data_url,
 * duration_s}` -- a base64 clip embedded directly, played by the shared
 * audio-player renderer below; `transcript` (Transcribe only) is `{text,
 * language, segments, srt, txt}`.
 *
 * Opening this page loads no models (01_PROJECT_DESIGN.md "When models load
 * and unload" -- the lazy-load rule): clicking a tab only toggles which
 * `.studio-view` is visible, and recording/uploading a clip only stages it
 * client-side -- neither fetches anything. Only a form's Submit does, and
 * even then this Task-5.1 stub never touches the Model Manager (that lands
 * with each tab's real engine, Tasks 5.2-5.5).
 *
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  // -------------------------------------------------------------------------
  // Fetch helpers (mirrors api.js / image_studio.js's error convention).
  // -------------------------------------------------------------------------

  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = body.detail || detail;
      } catch (err) {
        // No JSON body -- keep the statusText.
      }
      throw new Error(
        `${(options && options.method) || "GET"} ${path} failed: ${response.status} ${detail}`
      );
    }
    return response.json();
  }

  function postJSON(path, payload) {
    return requestJSON(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  const audioStudioApi = {
    listVoices() {
      return requestJSON("/api/audio_studio/voices");
    },
    clone(payload) {
      return postJSON("/api/audio_studio/clone", payload);
    },
    deleteVoice(voiceId) {
      return requestJSON(`/api/audio_studio/voices/${encodeURIComponent(voiceId)}`, {
        method: "DELETE",
      });
    },
    tts(payload) {
      return postJSON("/api/audio_studio/tts", payload);
    },
    listTTSEngines() {
      return requestJSON("/api/audio_studio/tts_engines");
    },
    exportVoice(voiceId) {
      return postJSON(`/api/audio_studio/voices/${encodeURIComponent(voiceId)}/export`, {});
    },
    importVoice(bundle) {
      return postJSON("/api/audio_studio/voices/import", { bundle: bundle });
    },
    transcribe(payload) {
      return postJSON("/api/audio_studio/transcribe", payload);
    },
    listVoiceModels() {
      return requestJSON("/api/audio_studio/voice_models");
    },
    convert(payload) {
      return postJSON("/api/audio_studio/convert", payload);
    },
    convertTrain(payload) {
      return postJSON("/api/audio_studio/convert/train", payload);
    },
    convertTrainStatus() {
      return requestJSON("/api/audio_studio/convert/train/status");
    },
    convertTrainCancel(jobId) {
      return postJSON("/api/audio_studio/convert/train/cancel", { job_id: jobId || null });
    },
    importVoiceModel(payload) {
      return postJSON("/api/audio_studio/voice_models/import", payload);
    },
    music(payload) {
      return postJSON("/api/audio_studio/music", payload);
    },
    musicRetake(payload) {
      return postJSON("/api/audio_studio/music/retake", payload);
    },
    musicRepaint(payload) {
      return postJSON("/api/audio_studio/music/repaint", payload);
    },
    musicExtend(payload) {
      return postJSON("/api/audio_studio/music/extend", payload);
    },
    musicMix(payload) {
      return postJSON("/api/audio_studio/music/mix", payload);
    },
    musicTags() {
      return requestJSON("/api/audio_studio/music/tags");
    },
    getJob(jobId) {
      return requestJSON(`/api/audio_studio/job/${encodeURIComponent(jobId)}`);
    },
  };

  function numberOrNull(value) {
    if (value === "" || value === null || value === undefined) {
      return null;
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  // -------------------------------------------------------------------------
  // Tab switcher -- pure client-side view toggling, no fetch. Fires
  // "studio-tab-change" so a tab can lazily refresh its own pickers
  // (Text->Speech's speaker list, Convert Voice's voice-model list) the
  // moment it becomes visible, and so every open microphone stream is
  // released the instant the user navigates away from its tab.
  // -------------------------------------------------------------------------

  function wireTabs() {
    const buttons = Array.from(document.querySelectorAll(".studio-mode"));
    const views = new Map(
      Array.from(document.querySelectorAll(".studio-view")).map((view) => [view.dataset.mode, view])
    );

    function activate(tabId) {
      buttons.forEach((button) => {
        const active = button.dataset.mode === tabId;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      views.forEach((view, id) => {
        view.hidden = id !== tabId;
      });
      document.dispatchEvent(new CustomEvent("studio-tab-change", { detail: { tab: tabId } }));
    }

    buttons.forEach((button) => button.addEventListener("click", () => activate(button.dataset.mode)));
  }

  // -------------------------------------------------------------------------
  // Generic sub-mode pill groups (Convert Voice's Convert/Train and
  // Speech/Singing toggles) -- mirrors image_studio.js's wirePillGroup.
  // -------------------------------------------------------------------------

  function wirePillGroup(pillsEl) {
    const scope = pillsEl.closest(".studio-view") || document;
    const buttons = Array.from(pillsEl.querySelectorAll(".studio-pill"));
    const validValues = new Set(buttons.map((b) => b.dataset.value));

    function relevantTargets() {
      return Array.from(scope.querySelectorAll("[data-show-for]")).filter((el) => {
        const values = el.dataset.showFor.split(",").map((s) => s.trim());
        return values.every((v) => validValues.has(v));
      });
    }

    function activate(value) {
      pillsEl.dataset.value = value;
      buttons.forEach((button) => {
        const active = button.dataset.value === value;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      relevantTargets().forEach((el) => {
        const values = el.dataset.showFor.split(",").map((s) => s.trim());
        el.hidden = !values.includes(value);
      });
      pillsEl.dispatchEvent(new CustomEvent("studio-pill-change", { detail: { value } }));
    }

    buttons.forEach((button) => button.addEventListener("click", () => activate(button.dataset.value)));
    activate(pillsEl.dataset.value || (buttons[0] && buttons[0].dataset.value));
  }

  function wireAllPillGroups() {
    document.querySelectorAll(".studio-pills").forEach(wirePillGroup);
  }

  // -------------------------------------------------------------------------
  // Audio source -- the Record/Upload sub-tabs shared by Transcribe, Clone
  // Voice, and Convert Voice. Deliberately its OWN class (`.audio-source-
  // tabs`, not `.studio-pills`) so `wireAllPillGroups()` above never
  // double-wires it -- this one also has to release the microphone on
  // switch-away, which the generic pill wiring does not do.
  //
  // Recording goes through the shared frontend/js/recorder.js component
  // (`OfflineAI.createAudioRecorder`); Upload is a plain file dropzone. Both
  // paths stage a base64 `data:audio/...` URL client-side -- nothing is
  // sent to the backend until the tab's own Submit.
  // -------------------------------------------------------------------------

  function readFileAsDataUrl(file, onLoaded) {
    const reader = new FileReader();
    reader.onload = () => onLoaded({ dataUrl: reader.result, name: file.name });
    reader.readAsDataURL(file);
  }

  // Trigger a browser download of a data: URL (used by voice export -- the
  // .oaivoice.json bundle travels as a data URL, no server file to fetch).
  function triggerDownload(dataUrl, filename) {
    const anchor = document.createElement("a");
    anchor.href = dataUrl;
    anchor.download = filename || "download";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  }

  function wireAudioSource(prefix, opts) {
    const options = opts || {};
    const tabsEl = document.getElementById(`${prefix}-source-tabs`);
    if (!tabsEl) {
      return null;
    }
    const recordPanel = document.getElementById(`${prefix}-record-panel`);
    const uploadPanel = document.getElementById(`${prefix}-upload-panel`);
    const recorderContainer = document.getElementById(`${prefix}-recorder`);
    const dropzone = document.getElementById(`${prefix}-dropzone`);
    const fileInput = dropzone ? dropzone.querySelector("input[type=file]") : null;
    const uploadInfo = document.getElementById(`${prefix}-upload-info`);

    const recorder = recorderContainer
      ? global.OfflineAI.createAudioRecorder({
          container: recorderContainer,
          maxSeconds: options.maxSeconds,
          hint: options.hint,
        })
      : null;

    let uploaded = null; // {dataUrl, name}

    function selectTab(which) {
      const recording = which === "record";
      Array.from(tabsEl.querySelectorAll(".audio-source-tab")).forEach((button) => {
        const active = button.dataset.value === which;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      tabsEl.dataset.value = which;
      if (recordPanel) recordPanel.hidden = !recording;
      if (uploadPanel) uploadPanel.hidden = recording;
      if (!recording && recorder) {
        recorder.stopStream();
      }
    }
    tabsEl.querySelectorAll(".audio-source-tab").forEach((button) => {
      button.addEventListener("click", () => selectTab(button.dataset.value));
    });
    selectTab(tabsEl.dataset.value || "record");

    function onUploadedFile(item) {
      uploaded = item;
      if (uploadInfo) {
        uploadInfo.textContent = `${item.name} ready.`;
        uploadInfo.hidden = false;
      }
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          fileInput.click();
        }
      });
      fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (file) {
          readFileAsDataUrl(file, onUploadedFile);
        }
        fileInput.value = "";
      });
      ["dragover", "dragleave", "drop"].forEach((type) => {
        dropzone.addEventListener(type, (event) => {
          event.preventDefault();
          if (type === "dragover") {
            dropzone.classList.add("studio-dropzone-active");
          } else {
            dropzone.classList.remove("studio-dropzone-active");
            const file =
              type === "drop" && event.dataTransfer && event.dataTransfer.files
                ? event.dataTransfer.files[0]
                : null;
            if (file) {
              readFileAsDataUrl(file, onUploadedFile);
            }
          }
        });
      });
    }

    return {
      /** The staged clip as a base64 data URL (record or upload, whichever
       * sub-tab is active), or null if nothing is staged yet. */
      getAudio() {
        if (tabsEl.dataset.value === "upload") {
          return uploaded ? uploaded.dataUrl : null;
        }
        const clip = recorder ? recorder.getClip() : null;
        return clip ? clip.dataUrl : null;
      },
      reset() {
        if (recorder) recorder.reset();
        uploaded = null;
        if (uploadInfo) {
          uploadInfo.hidden = true;
          uploadInfo.textContent = "";
        }
      },
      stopStream() {
        if (recorder) recorder.stopStream();
      },
    };
  }

  // Every wireAudioSource() instance, so a tab switch / page leave can
  // release every open microphone at once (privacy -- nothing should keep
  // a capture device live longer than it must).
  const audioSources = [];

  function stopAllAudioSources() {
    audioSources.forEach((source) => {
      if (source) {
        source.stopStream();
      }
    });
  }

  // -------------------------------------------------------------------------
  // Multi-file audio dropzone -- Convert Voice's training dataset upload
  // (many clean recordings of one voice). No recorder option here; a
  // dataset is assembled from existing files.
  // -------------------------------------------------------------------------

  function wireAudioMultiDropzone(prefix) {
    const dropzone = document.getElementById(`${prefix}-dropzone`);
    if (!dropzone) {
      return null;
    }
    const fileInput = dropzone.querySelector("input[type=file]");
    const listEl = document.getElementById(`${prefix}-file-list`);
    let files = []; // [{dataUrl, name}]

    function render() {
      if (!listEl) return;
      listEl.innerHTML = "";
      files.forEach((item, index) => {
        const chip = document.createElement("span");
        chip.className = "audio-file-chip";
        const label = document.createElement("span");
        label.textContent = item.name;
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "audio-file-chip-remove";
        remove.setAttribute("aria-label", "Remove file");
        remove.textContent = "×"; // ×
        remove.addEventListener("click", () => {
          files.splice(index, 1);
          render();
        });
        chip.appendChild(label);
        chip.appendChild(remove);
        listEl.appendChild(chip);
      });
    }

    function addFiles(fileList) {
      Array.from(fileList || []).forEach((file) => {
        readFileAsDataUrl(file, (item) => {
          files.push(item);
          render();
        });
      });
    }

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      addFiles(fileInput.files);
      fileInput.value = "";
    });
    ["dragover", "dragleave", "drop"].forEach((type) => {
      dropzone.addEventListener(type, (event) => {
        event.preventDefault();
        if (type === "dragover") {
          dropzone.classList.add("studio-dropzone-active");
        } else {
          dropzone.classList.remove("studio-dropzone-active");
          if (type === "drop" && event.dataTransfer && event.dataTransfer.files) {
            addFiles(event.dataTransfer.files);
          }
        }
      });
    });

    return {
      getFiles: () => files.map((item) => item.dataUrl),
      clear: () => {
        files = [];
        render();
      },
    };
  }

  // -------------------------------------------------------------------------
  // The shared audio player -- every tab's results area (01_PROJECT_DESIGN.md
  // §5.4: "a results area using a shared audio player component (HTML5
  // <audio>, download button)"). Transcribe reuses it to play back the
  // SOURCE clip (it produces a transcript, not new audio) -- the frontend
  // already holds that clip locally, so no extra fetch is needed.
  // -------------------------------------------------------------------------

  function renderAudioResult(key, audio) {
    const wrap = document.getElementById(`${key}-player`);
    const empty = document.getElementById(`${key}-empty`);
    if (!wrap) {
      return;
    }
    if (!audio) {
      wrap.hidden = true;
      if (empty) empty.hidden = false;
      return;
    }
    wrap.hidden = false;
    if (empty) empty.hidden = true;
    const audioEl = wrap.querySelector("audio");
    const downloadLink = wrap.querySelector("a.audio-download");
    const metaEl = wrap.querySelector(".audio-player-meta");
    if (audioEl) {
      audioEl.src = audio.data_url;
    }
    if (downloadLink) {
      downloadLink.href = audio.data_url;
      downloadLink.download = audio.filename || "result.wav";
    }
    if (metaEl) {
      metaEl.textContent = audio.duration_s ? `${audio.duration_s.toFixed(1)}s` : "";
    }
  }

  function showJobError(key, message) {
    const el = document.getElementById(`${key}-job-error`);
    if (el) {
      el.textContent = message || "";
      el.hidden = !message;
    }
  }

  // -------------------------------------------------------------------------
  // The shared job poll -- every tab's progress bar reads
  // GET /api/audio_studio/job/{id}. Keyed by a per-pane string so a fresh
  // submission supersedes (and stops) a still-running poll from the same
  // pane, instead of two polls racing to update the same DOM.
  // -------------------------------------------------------------------------

  const POLL_INTERVAL_MS = 400;
  const activePolls = {}; // key -> {jobId, timer}

  function pollJob(key, jobId, ids, onDone, onError) {
    const previous = activePolls[key];
    if (previous && previous.timer) {
      clearTimeout(previous.timer);
    }
    const state = { jobId, timer: null };
    activePolls[key] = state;

    const progressEl = document.getElementById(ids.progressId);
    const phaseEl = document.getElementById(ids.phaseId);
    const fillEl = document.getElementById(ids.fillId);
    if (progressEl) {
      progressEl.hidden = false;
    }

    function finish(action) {
      if (activePolls[key] === state) {
        delete activePolls[key];
      }
      if (progressEl) {
        progressEl.hidden = true;
      }
      action();
    }

    function tick() {
      if (activePolls[key] !== state) {
        return; // superseded by a newer submission
      }
      audioStudioApi
        .getJob(jobId)
        .then((job) => {
          if (activePolls[key] !== state) {
            return;
          }
          if (phaseEl) {
            phaseEl.textContent = job.phase || "Working…";
          }
          if (fillEl) {
            fillEl.style.width = Math.round((job.progress || 0) * 100) + "%";
          }
          if (job.status === "complete") {
            finish(() => onDone(job));
          } else if (job.status === "error") {
            finish(() => onError(job.error || "the job failed"));
          } else if (job.status === "cancelled") {
            finish(() => onError("cancelled"));
          } else {
            state.timer = setTimeout(tick, POLL_INTERVAL_MS);
          }
        })
        .catch((err) => {
          if (activePolls[key] === state) {
            finish(() => onError(err.message));
          }
        });
    }
    tick();
  }

  // -------------------------------------------------------------------------
  // Transcript rendering -- text, clickable timestamped segments (seeks the
  // shared player), and .txt/.srt downloads (built client-side from the
  // job's own srt/txt strings -- no extra fetch).
  // -------------------------------------------------------------------------

  function formatTimestamp(seconds) {
    const total = Math.max(0, Math.round(seconds || 0));
    const minutes = Math.floor(total / 60);
    const secs = total % 60;
    return `${minutes}:${String(secs).padStart(2, "0")}`;
  }

  function seekSharedPlayer(key, seconds) {
    const wrap = document.getElementById(`${key}-player`);
    const audioEl = wrap ? wrap.querySelector("audio") : null;
    if (audioEl) {
      audioEl.currentTime = seconds;
      audioEl.play().catch(() => {
        /* autoplay can be blocked -- the user can press play manually */
      });
    }
  }

  function textDownloadUrl(text, mime) {
    return `data:${mime};charset=utf-8,${encodeURIComponent(text)}`;
  }

  // Display names for the language picker's 7 codes, plus the extra codes
  // the sandbox mock's "auto-detect" cycle can land on -- anything else
  // (a real whisper run can detect ~99 languages) just falls back to the
  // raw code so the label is never blank.
  const LANGUAGE_NAMES = {
    en: "English", es: "Spanish", fr: "French", de: "German", ru: "Russian",
    zh: "Chinese", ja: "Japanese", pt: "Portuguese", it: "Italian", ko: "Korean",
  };

  function renderTranscript(key, transcript) {
    const resultEl = document.getElementById(`${key}-transcript-result`);
    if (!resultEl) {
      return;
    }
    if (!transcript) {
      resultEl.hidden = true;
      return;
    }
    resultEl.hidden = false;
    const textEl = document.getElementById(`${key}-text`);
    const languageEl = document.getElementById(`${key}-language`);
    const segmentsEl = document.getElementById(`${key}-segments`);
    const downloadTxt = document.getElementById(`${key}-download-txt`);
    const downloadSrt = document.getElementById(`${key}-download-srt`);
    if (textEl) {
      textEl.textContent = transcript.text;
    }
    if (languageEl) {
      const code = transcript.language || "";
      const name = LANGUAGE_NAMES[code];
      languageEl.textContent = code ? `Language: ${name ? `${name} (${code})` : code}` : "";
    }
    if (segmentsEl) {
      segmentsEl.innerHTML = "";
      (transcript.segments || []).forEach((segment) => {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "transcript-segment";
        row.textContent = `[${formatTimestamp(segment.start)}] ${segment.text}`;
        row.addEventListener("click", () => seekSharedPlayer(key, segment.start));
        segmentsEl.appendChild(row);
      });
    }
    if (downloadTxt) {
      downloadTxt.href = textDownloadUrl(transcript.txt, "text/plain");
      downloadTxt.download = "transcript.txt";
    }
    if (downloadSrt) {
      downloadSrt.href = textDownloadUrl(transcript.srt, "application/x-subrip");
      downloadSrt.download = "transcript.srt";
    }
  }

  // -------------------------------------------------------------------------
  // Text -> Speech (Task 5.2 wires the real XTTS-v2 synthesize()).
  // -------------------------------------------------------------------------

  function loadVoicesInto(selectEl) {
    if (!selectEl) {
      return Promise.resolve();
    }
    return audioStudioApi.listVoices().then((result) => {
      const previous = selectEl.value;
      selectEl.innerHTML = "";
      (result.voices || []).forEach((voice) => {
        const option = document.createElement("option");
        option.value = voice.id;
        option.textContent = voice.kind === "cloned" ? `${voice.name} (cloned)` : voice.name;
        selectEl.appendChild(option);
      });
      if (previous && Array.from(selectEl.options).some((o) => o.value === previous)) {
        selectEl.value = previous;
      }
    });
  }

  // Load the Text->Speech engine picker. It only shows when there is more
  // than one engine to choose from (i.e. the optional Higgs pack is enabled +
  // present) -- otherwise XTTS-v2 is the silent default.
  function loadTTSEngines(selectEl, fieldEl) {
    if (!selectEl) {
      return Promise.resolve();
    }
    return audioStudioApi.listTTSEngines().then((result) => {
      const engines = (result.engines || []).filter((e) => e.available);
      selectEl.innerHTML = "";
      engines.forEach((engine) => {
        const option = document.createElement("option");
        option.value = engine.id;
        option.textContent = engine.label;
        if (engine.default) {
          option.selected = true;
        }
        selectEl.appendChild(option);
      });
      if (fieldEl) {
        fieldEl.hidden = engines.length < 2;
      }
    });
  }

  function wireTTS() {
    const form = document.getElementById("tts-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("tts-submit");
    const errorEl = document.getElementById("tts-error");
    const speakerSelect = document.getElementById("tts-speaker");
    const engineSelect = document.getElementById("tts-engine");
    const engineField = document.getElementById("tts-engine-field");

    loadVoicesInto(speakerSelect).catch((err) => console.error("audio_studio: could not load voices", err));
    loadTTSEngines(engineSelect, engineField).catch((err) =>
      console.error("audio_studio: could not load engines", err)
    );
    document.addEventListener("studio-tab-change", (event) => {
      if (event.detail.tab === "tts") {
        loadVoicesInto(speakerSelect).catch((err) => console.error("audio_studio: could not load voices", err));
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const text = document.getElementById("tts-text").value.trim();
      if (!text) {
        errorEl.textContent = "Enter some text to speak.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("tts", null);
      try {
        const job = await audioStudioApi.tts({
          text: text,
          language: document.getElementById("tts-language").value,
          speaker: speakerSelect.value || null,
          engine: (engineSelect && engineSelect.value) || "xtts",
        });
        pollJob(
          "tts",
          job.id,
          { progressId: "tts-progress", phaseId: "tts-phase", fillId: "tts-progress-fill" },
          (finished) => {
            renderAudioResult("tts", finished.audio);
            submit.disabled = false;
          },
          (message) => {
            showJobError("tts", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Transcribe (Task 5.3 wires real faster-whisper large-v3).
  // -------------------------------------------------------------------------

  function wireTranscribe() {
    const form = document.getElementById("transcribe-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("transcribe-submit");
    const errorEl = document.getElementById("transcribe-error");
    const languageHint = document.getElementById("transcribe-language-hint");
    const source = wireAudioSource("transcribe", {
      maxSeconds: 300,
      hint: "Up to 5 minutes -- longer files finish as an async job.",
    });
    audioSources.push(source);

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const audioDataUrl = source ? source.getAudio() : null;
      if (!audioDataUrl) {
        errorEl.textContent = "Record or upload a clip to transcribe first.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("transcribe", null);
      // Play back the source clip immediately -- Transcribe produces a
      // transcript, not new audio, and the frontend already holds this clip.
      renderAudioResult("transcribe", { data_url: audioDataUrl, filename: "clip", duration_s: 0 });
      try {
        const job = await audioStudioApi.transcribe({
          audio: audioDataUrl,
          language_hint: languageHint.value || null,
        });
        pollJob(
          "transcribe",
          job.id,
          {
            progressId: "transcribe-progress",
            phaseId: "transcribe-phase",
            fillId: "transcribe-progress-fill",
          },
          (finished) => {
            renderTranscript("transcribe", finished.transcript);
            submit.disabled = false;
          },
          (message) => {
            showJobError("transcribe", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Clone Voice (Task 5.2 wires real XTTS-v2 cloning + disk export/import).
  // -------------------------------------------------------------------------

  function renderVoiceList(voices) {
    const listEl = document.getElementById("clone-voices-list");
    const emptyEl = document.getElementById("clone-voices-empty");
    if (!listEl) {
      return;
    }
    const cloned = (voices || []).filter((v) => v.kind === "cloned");
    listEl.innerHTML = "";
    cloned.forEach((voice) => {
      const row = document.createElement("div");
      row.className = "voice-row";

      const label = document.createElement("span");
      label.className = "voice-row-name";
      const seconds = voice.duration_s || 0;
      label.textContent = `${voice.name} (~${seconds.toFixed(1)}s)`;
      row.appendChild(label);

      if (voice.preview_data_url) {
        const audioEl = document.createElement("audio");
        audioEl.controls = true;
        audioEl.src = voice.preview_data_url;
        row.appendChild(audioEl);

        // Export as a self-contained .oaivoice.json bundle (name + reference
        // clip) so the voice survives a restart via re-import.
        const exportBtn = document.createElement("button");
        exportBtn.type = "button";
        exportBtn.className = "hub-secondary";
        exportBtn.textContent = "Export";
        exportBtn.addEventListener("click", () => {
          audioStudioApi
            .exportVoice(voice.id)
            .then((bundle) => triggerDownload(bundle.data_url, bundle.filename))
            .catch((err) => console.error("audio_studio: export voice failed", err));
        });
        row.appendChild(exportBtn);
      }

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "hub-secondary voice-row-delete";
      deleteBtn.textContent = "Delete";
      deleteBtn.addEventListener("click", () => {
        audioStudioApi
          .deleteVoice(voice.id)
          .then(refreshVoiceList)
          .catch((err) => console.error("audio_studio: delete voice failed", err));
      });
      row.appendChild(deleteBtn);

      listEl.appendChild(row);
    });
    if (emptyEl) {
      emptyEl.hidden = cloned.length > 0;
    }
  }

  function refreshVoiceList() {
    return audioStudioApi.listVoices().then((result) => {
      renderVoiceList(result.voices);
      return result;
    });
  }

  function wireClone() {
    const form = document.getElementById("clone-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("clone-submit");
    const errorEl = document.getElementById("clone-error");
    const nameInput = document.getElementById("clone-name");
    const source = wireAudioSource("clone", {
      maxSeconds: 30,
      hint: "~6 seconds is plenty -- speak naturally, one clean take.",
    });
    audioSources.push(source);

    // Import a previously-exported .oaivoice.json bundle (the "reuse across
    // restarts by re-uploading" path).
    const importInput = document.getElementById("clone-import-input");
    const importBtn = document.getElementById("clone-import-btn");
    const importError = document.getElementById("clone-import-error");
    if (importBtn && importInput) {
      importBtn.addEventListener("click", () => importInput.click());
      importInput.addEventListener("change", () => {
        const file = importInput.files && importInput.files[0];
        importInput.value = "";
        if (!file) {
          return;
        }
        if (importError) importError.hidden = true;
        readFileAsDataUrl(file, (item) => {
          audioStudioApi
            .importVoice(item.dataUrl)
            .then(refreshVoiceList)
            .catch((err) => {
              if (importError) {
                importError.textContent = err.message;
                importError.hidden = false;
              }
            });
        });
      });
    }

    refreshVoiceList().catch((err) => console.error("audio_studio: could not load voices", err));
    document.addEventListener("studio-tab-change", (event) => {
      if (event.detail.tab === "clone") {
        refreshVoiceList().catch((err) => console.error("audio_studio: could not load voices", err));
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const name = nameInput.value.trim();
      const audioDataUrl = source ? source.getAudio() : null;
      if (!name) {
        errorEl.textContent = "Give this voice a name.";
        errorEl.hidden = false;
        return;
      }
      if (!audioDataUrl) {
        errorEl.textContent = "Record or upload a reference clip first.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      try {
        await audioStudioApi.clone({ name: name, audio: audioDataUrl });
        nameInput.value = "";
        source.reset();
        await refreshVoiceList();
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
      } finally {
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Convert Voice -- conversion + train-a-voice (Task 5.4 wires real RVC).
  // -------------------------------------------------------------------------

  function wireConvert() {
    const submodePills = document.getElementById("convert-submode-pills");
    if (!submodePills) {
      return;
    }

    // -- Convert ---------------------------------------------------------------
    const form = document.getElementById("convert-form");
    const submit = document.getElementById("convert-submit");
    const errorEl = document.getElementById("convert-error");
    const modePills = document.getElementById("convert-mode-pills");
    const voiceModelSelect = document.getElementById("convert-voice-model");
    const transposeInput = document.getElementById("convert-transpose");
    const transposeValue = document.getElementById("convert-transpose-value");
    const indexRateInput = document.getElementById("convert-index-rate");
    const indexRateValue = document.getElementById("convert-index-rate-value");
    const source = wireAudioSource("convert", {
      maxSeconds: 120,
      hint: "Record or upload the clip to convert.",
    });
    audioSources.push(source);

    // The Speech/Singing toggle's tuned index-rate defaults (singing tracks
    // the target voice more closely -- "RMVPE + tuned index"). Reflected in the
    // slider when the mode changes; the user can still override it.
    const MODE_INDEX_RATE = { speech: 0.5, singing: 0.75 };

    transposeInput.addEventListener("input", () => {
      transposeValue.textContent = transposeInput.value;
    });
    indexRateInput.addEventListener("input", () => {
      indexRateValue.textContent = indexRateInput.value;
    });
    modePills.addEventListener("studio-pill-change", () => {
      const preset = MODE_INDEX_RATE[modePills.dataset.value];
      if (preset !== undefined) {
        indexRateInput.value = String(preset);
        indexRateValue.textContent = String(preset);
      }
    });

    function loadVoiceModels() {
      return audioStudioApi
        .listVoiceModels()
        .then((result) => {
          const keep = voiceModelSelect.value;
          voiceModelSelect.innerHTML = "";
          const models = result.voice_models || [];
          if (!models.length) {
            const option = document.createElement("option");
            option.value = "";
            option.textContent = "No voice models yet — import or train one";
            voiceModelSelect.appendChild(option);
            return;
          }
          models.forEach((model) => {
            const option = document.createElement("option");
            option.value = model.id;
            option.textContent = model.label + (model.has_index ? "" : " (no index)");
            voiceModelSelect.appendChild(option);
          });
          if (keep && models.some((m) => m.id === keep)) {
            voiceModelSelect.value = keep;
          }
        })
        .catch((err) => console.error("audio_studio: could not load voice models", err));
    }
    loadVoiceModels();
    document.addEventListener("studio-tab-change", (event) => {
      if (event.detail.tab === "convert") {
        loadVoiceModels();
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const audioDataUrl = source ? source.getAudio() : null;
      if (!audioDataUrl) {
        errorEl.textContent = "Record or upload a clip to convert first.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("convert", null);
      try {
        const job = await audioStudioApi.convert({
          mode: modePills.dataset.value,
          audio: audioDataUrl,
          voice_model_id: voiceModelSelect.value || null,
          transpose: Number(transposeInput.value),
          index_rate: Number(indexRateInput.value),
        });
        pollJob(
          "convert",
          job.id,
          { progressId: "convert-progress", phaseId: "convert-phase", fillId: "convert-progress-fill" },
          (finished) => {
            renderAudioResult("convert", finished.audio);
            submit.disabled = false;
          },
          (message) => {
            showJobError("convert", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });

    // -- Import a voice model (.pth + optional .index) ---------------------------
    const importPth = document.getElementById("convert-import-pth");
    const importIndex = document.getElementById("convert-import-index");
    const importName = document.getElementById("convert-import-name");
    const importSubmit = document.getElementById("convert-import-submit");
    const importError = document.getElementById("convert-import-error");
    const importInfo = document.getElementById("convert-import-info");
    if (importSubmit) {
      importSubmit.addEventListener("click", async () => {
        importError.hidden = true;
        importInfo.hidden = true;
        const name = (importName.value || "").trim();
        const pthFile = importPth.files && importPth.files[0];
        if (!name) {
          importError.textContent = "Give the imported voice a name.";
          importError.hidden = false;
          return;
        }
        if (!pthFile) {
          importError.textContent = "Choose a .pth model file.";
          importError.hidden = false;
          return;
        }
        importSubmit.disabled = true;
        try {
          const pth = await new Promise((res) => readFileAsDataUrl(pthFile, (r) => res(r.dataUrl)));
          let index = null;
          const indexFile = importIndex.files && importIndex.files[0];
          if (indexFile) {
            index = await new Promise((res) => readFileAsDataUrl(indexFile, (r) => res(r.dataUrl)));
          }
          const entry = await audioStudioApi.importVoiceModel({ name, pth, index });
          await loadVoiceModels();
          voiceModelSelect.value = entry.id;
          importInfo.textContent = `Imported “${entry.label}”.`;
          importInfo.hidden = false;
          importName.value = "";
          importPth.value = "";
          importIndex.value = "";
        } catch (err) {
          importError.textContent = err.message;
          importError.hidden = false;
        } finally {
          importSubmit.disabled = false;
        }
      });
    }

    // -- Train a voice (long-running exclusive-GPU job) --------------------------
    const trainForm = document.getElementById("convert-train-form");
    const trainSubmit = document.getElementById("convert-train-submit");
    const trainCancel = document.getElementById("convert-train-cancel");
    const trainError = document.getElementById("convert-train-error");
    const trainSummary = document.getElementById("convert-train-summary");
    const trainNameInput = document.getElementById("convert-train-name");
    const trainMode = document.getElementById("convert-mode-pills");
    const downloadsBox = document.getElementById("convert-train-downloads");
    const downloadPth = document.getElementById("convert-train-download-pth");
    const downloadIndex = document.getElementById("convert-train-download-index");
    const dataset = wireAudioMultiDropzone("convert-train");
    let activeTrainingJobId = null;

    function showDownloads(meta) {
      if (!downloadsBox) {
        return;
      }
      const hasPth = Boolean(meta && meta.download_url);
      const hasIndex = Boolean(meta && meta.index_download_url);
      if (hasPth) {
        downloadPth.href = meta.download_url;
        downloadPth.hidden = false;
      }
      if (hasIndex) {
        downloadIndex.href = meta.index_download_url;
        downloadIndex.hidden = false;
      }
      downloadsBox.hidden = !(hasPth || hasIndex);
    }

    function attachTrainingJob(jobId, { resumed } = {}) {
      activeTrainingJobId = jobId;
      trainSubmit.disabled = true;
      trainCancel.hidden = false;
      trainError.hidden = true;
      if (resumed) {
        trainSummary.hidden = false;
        trainSummary.textContent = "Re-attached to a training run in progress…";
      }
      pollJob(
        "convert-train",
        jobId,
        {
          progressId: "convert-train-progress",
          phaseId: "convert-train-phase",
          fillId: "convert-train-progress-fill",
        },
        (finished) => {
          activeTrainingJobId = null;
          trainSubmit.disabled = false;
          trainCancel.hidden = true;
          trainSummary.hidden = false;
          trainSummary.textContent = finished.phase;
          showDownloads(finished.meta || {});
          loadVoiceModels(); // the new voice model shows up in the Convert picker
        },
        (message) => {
          activeTrainingJobId = null;
          trainSubmit.disabled = false;
          trainCancel.hidden = true;
          if (message === "cancelled") {
            trainSummary.hidden = false;
            trainSummary.textContent = "Training cancelled.";
          } else {
            trainError.textContent = message;
            trainError.hidden = false;
          }
        }
      );
    }

    trainForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      trainError.hidden = true;
      trainSummary.hidden = true;
      if (downloadsBox) {
        downloadsBox.hidden = true;
        downloadPth.hidden = true;
        downloadIndex.hidden = true;
      }
      const name = trainNameInput.value.trim();
      const files = dataset ? dataset.getFiles() : [];
      if (!name) {
        trainError.textContent = "Give this voice model a name.";
        trainError.hidden = false;
        return;
      }
      if (!files.length) {
        trainError.textContent = "Upload at least one clean audio file (10+ minutes recommended).";
        trainError.hidden = false;
        return;
      }
      trainSubmit.disabled = true;
      try {
        const job = await audioStudioApi.convertTrain({
          name: name,
          dataset: files,
          mode: trainMode ? trainMode.dataset.value : "speech",
        });
        attachTrainingJob(job.id);
      } catch (err) {
        trainError.textContent = err.message;
        trainError.hidden = false;
        trainSubmit.disabled = false;
      }
    });

    trainCancel.addEventListener("click", async () => {
      trainCancel.disabled = true;
      try {
        await audioStudioApi.convertTrainCancel(activeTrainingJobId);
      } catch (err) {
        trainError.textContent = err.message;
        trainError.hidden = false;
      } finally {
        trainCancel.disabled = false;
      }
    });

    // Re-attach to a long-running run after a reload / navigating back (the run
    // lives outside the session, so leaving the page never stops it).
    function reattachRunningTraining() {
      audioStudioApi
        .convertTrainStatus()
        .then((status) => {
          if (status.active && status.job && status.job.id !== activeTrainingJobId) {
            attachTrainingJob(status.job.id, { resumed: true });
          }
        })
        .catch(() => {
          /* no run in progress / endpoint unavailable -- nothing to re-attach */
        });
    }
    reattachRunningTraining();
    document.addEventListener("studio-tab-change", (event) => {
      if (event.detail.tab === "convert" && !activeTrainingJobId) {
        reattachRunningTraining();
      }
    });
  }

  // -------------------------------------------------------------------------
  // Make Music (Task 5.5 wires real ACE-Step): text->music / text+lyrics->sung
  // (with structure-tag hints) / optional reference audio; the iterative ops
  // Retake / Repaint / Extend on the current result; and the "add my vocal"
  // mixer sub-pane (generate an instrumental, then mix the user's vocal over
  // it). Every op starts a job the shared poll drives, and updates the tracked
  // current-result id so the next op chains off the freshest track.
  // -------------------------------------------------------------------------

  // A minimal single-file dropzone (the reference clip) -- the upload half of
  // wireAudioSource without a recorder, staged as a base64 data URL.
  function wireSingleUpload(prefix) {
    const dropzone = document.getElementById(`${prefix}-dropzone`);
    const info = document.getElementById(`${prefix}-info`);
    const fileInput = dropzone ? dropzone.querySelector("input[type=file]") : null;
    let staged = null;
    function set(item) {
      staged = item;
      if (info) {
        info.textContent = item ? `${item.name} ready.` : "";
        info.hidden = !item;
      }
    }
    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          fileInput.click();
        }
      });
      fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (file) readFileAsDataUrl(file, set);
        fileInput.value = "";
      });
      ["dragover", "dragleave", "drop"].forEach((type) => {
        dropzone.addEventListener(type, (event) => {
          event.preventDefault();
          if (type === "dragover") {
            dropzone.classList.add("studio-dropzone-active");
          } else {
            dropzone.classList.remove("studio-dropzone-active");
            const file =
              type === "drop" && event.dataTransfer && event.dataTransfer.files
                ? event.dataTransfer.files[0]
                : null;
            if (file) readFileAsDataUrl(file, set);
          }
        });
      });
    }
    return {
      get: () => (staged ? staged.dataUrl : null),
      reset: () => set(null),
    };
  }

  function wireSliderLabel(inputId, labelId, suffix) {
    const input = document.getElementById(inputId);
    const label = document.getElementById(labelId);
    if (!input || !label) return input;
    const update = () => {
      label.textContent = input.value + suffix;
    };
    input.addEventListener("input", update);
    update();
    return input;
  }

  function wireMusic() {
    const form = document.getElementById("music-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("music-submit");
    const errorEl = document.getElementById("music-error");
    const lyricsEl = document.getElementById("music-lyrics");
    const durationInput = wireSliderLabel("music-duration", "music-duration-value", "s");
    const reference = wireSingleUpload("music-ref");
    const vocalSource = wireAudioSource("music-vocal", {
      hint: "Sing over the backing — around the track's length.",
    });
    audioSources.push(vocalSource);

    const offsetInput = wireSliderLabel("music-vocal-offset", "music-vocal-offset-value", "s");
    const gainInput = wireSliderLabel("music-vocal-gain", "music-vocal-gain-value", " dB");
    const repaintStart = wireSliderLabel("music-repaint-start", "music-repaint-start-value", "s");
    const repaintEnd = wireSliderLabel("music-repaint-end", "music-repaint-end-value", "s");
    const extendInput = wireSliderLabel("music-extend-s", "music-extend-s-value", "s");

    const opsEl = document.getElementById("music-ops");
    const opsError = document.getElementById("music-ops-error");
    const opButtons = [
      "music-retake",
      "music-repaint-toggle",
      "music-extend-toggle",
      "music-repaint-submit",
      "music-extend-submit",
    ].map((id) => document.getElementById(id));
    const mixSubmit = document.getElementById("music-mix-submit");
    const mixError = document.getElementById("music-mix-error");

    let currentResultId = null;
    let currentDuration = 0;

    // -- structure-tag hint chips (GET /music/tags) -------------------------
    audioStudioApi
      .musicTags()
      .then((data) => {
        const hints = document.getElementById("music-tag-hints");
        if (!hints || !data || !Array.isArray(data.tags)) return;
        data.tags.forEach((tag) => {
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "music-tag";
          chip.textContent = tag;
          chip.addEventListener("click", () => insertLyricTag(tag));
          hints.appendChild(chip);
        });
      })
      .catch(() => {
        /* tag hints are a nicety; the editor works without them */
      });

    function insertLyricTag(tag) {
      if (!lyricsEl) return;
      const start = typeof lyricsEl.selectionStart === "number" ? lyricsEl.selectionStart : lyricsEl.value.length;
      const end = typeof lyricsEl.selectionEnd === "number" ? lyricsEl.selectionEnd : lyricsEl.value.length;
      const before = lyricsEl.value.slice(0, start);
      const needsNewline = before.length > 0 && !before.endsWith("\n");
      const inserted = (needsNewline ? "\n" : "") + tag + "\n";
      lyricsEl.value = before + inserted + lyricsEl.value.slice(end);
      const caret = start + inserted.length;
      lyricsEl.focus();
      lyricsEl.setSelectionRange(caret, caret);
    }

    // -- shared busy state + result handling --------------------------------
    function setBusy(busy) {
      submit.disabled = busy;
      if (mixSubmit) mixSubmit.disabled = busy;
      opButtons.forEach((button) => {
        if (button) button.disabled = busy;
      });
    }

    function clampRangeSliders() {
      const max = Math.max(1, Math.round(currentDuration));
      [repaintStart, repaintEnd].forEach((slider) => {
        if (slider) slider.max = String(max);
      });
      if (repaintEnd && Number(repaintEnd.value) > max) {
        repaintEnd.value = String(max);
      }
      if (repaintStart && Number(repaintStart.value) > max) {
        repaintStart.value = String(Math.max(0, max - 1));
      }
      if (offsetInput) {
        offsetInput.max = String(Math.max(max, 60));
      }
      [
        ["music-repaint-start", "music-repaint-start-value", "s"],
        ["music-repaint-end", "music-repaint-end-value", "s"],
      ].forEach(([iid, lid, suffix]) => {
        const el = document.getElementById(iid);
        const lbl = document.getElementById(lid);
        if (el && lbl) lbl.textContent = el.value + suffix;
      });
    }

    function onMusicResult(job) {
      renderAudioResult("music", job.audio);
      currentResultId = (job.meta && job.meta.result_id) || null;
      currentDuration = (job.audio && job.audio.duration_s) || 0;
      if (opsEl) opsEl.hidden = !currentResultId;
      clampRangeSliders();
      setBusy(false);
    }

    // Run a music op: disable the controls, poll the job, then refresh the
    // current result (or surface the error). `errorTarget` is the pane whose
    // inline error line shows a request-time failure.
    function submitMusicOp(apiPromise, errorTarget) {
      if (errorTarget) errorTarget.hidden = true;
      showJobError("music", null);
      setBusy(true);
      apiPromise
        .then((job) => {
          pollJob(
            "music",
            job.id,
            { progressId: "music-progress", phaseId: "music-phase", fillId: "music-progress-fill" },
            (finished) => onMusicResult(finished),
            (message) => {
              showJobError("music", message);
              setBusy(false);
            }
          );
        })
        .catch((err) => {
          if (errorTarget) {
            errorTarget.textContent = err.message;
            errorTarget.hidden = false;
          } else {
            showJobError("music", err.message);
          }
          setBusy(false);
        });
    }

    // -- Generate -----------------------------------------------------------
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const prompt = document.getElementById("music-prompt").value.trim();
      if (!prompt) {
        errorEl.textContent = "Describe the music you want.";
        errorEl.hidden = false;
        return;
      }
      submitMusicOp(
        audioStudioApi.music({
          prompt: prompt,
          lyrics: lyricsEl.value || null,
          duration: Number(durationInput.value),
          seed: numberOrNull(document.getElementById("music-seed").value),
          instrumental: document.getElementById("music-instrumental").checked,
          reference_audio: reference.get(),
        }),
        errorEl
      );
    });

    // -- Retake / Repaint / Extend ------------------------------------------
    document.getElementById("music-retake").addEventListener("click", () => {
      if (!currentResultId) return;
      submitMusicOp(audioStudioApi.musicRetake({ result_id: currentResultId }), opsError);
    });

    document.getElementById("music-repaint-toggle").addEventListener("click", () => {
      togglePanel("music-repaint-panel");
    });
    document.getElementById("music-extend-toggle").addEventListener("click", () => {
      togglePanel("music-extend-panel");
    });

    document.getElementById("music-repaint-submit").addEventListener("click", () => {
      if (!currentResultId) return;
      const start = Number(repaintStart.value);
      const end = Number(repaintEnd.value);
      if (end <= start) {
        opsError.textContent = "Repaint end must be after the start.";
        opsError.hidden = false;
        return;
      }
      submitMusicOp(
        audioStudioApi.musicRepaint({ result_id: currentResultId, start_s: start, end_s: end }),
        opsError
      );
    });

    document.getElementById("music-extend-submit").addEventListener("click", () => {
      if (!currentResultId) return;
      submitMusicOp(
        audioStudioApi.musicExtend({ result_id: currentResultId, extend_s: Number(extendInput.value) }),
        opsError
      );
    });

    function togglePanel(id) {
      const panel = document.getElementById(id);
      if (panel) panel.hidden = !panel.hidden;
    }

    // -- Add my vocal (mix) -------------------------------------------------
    mixSubmit.addEventListener("click", () => {
      if (mixError) mixError.hidden = true;
      const vocal = vocalSource ? vocalSource.getAudio() : null;
      if (!vocal) {
        mixError.textContent = "Record or upload your vocal first.";
        mixError.hidden = false;
        return;
      }
      const payload = {
        vocal: vocal,
        offset_s: Number(offsetInput.value),
        vocal_gain_db: Number(gainInput.value),
      };
      if (currentResultId) {
        // Mix over the current track (no model load -- pure DSP).
        payload.result_id = currentResultId;
      } else {
        // No track yet: generate a fresh instrumental from the prompt.
        const prompt = document.getElementById("music-prompt").value.trim();
        if (!prompt) {
          mixError.textContent = "Add a prompt (or generate a track first) to make a backing.";
          mixError.hidden = false;
          return;
        }
        payload.prompt = prompt;
        payload.duration = Number(durationInput.value);
      }
      submitMusicOp(audioStudioApi.musicMix(payload), mixError);
    });
  }

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------

  function init() {
    wireTabs();
    wireAllPillGroups();
    wireTTS();
    wireTranscribe();
    wireClone();
    wireConvert();
    wireMusic();
    // Privacy: never leave a microphone live once the user steers away from
    // the tab that opened it, or leaves the page entirely.
    document.addEventListener("studio-tab-change", stopAllAudioSources);
    window.addEventListener("pagehide", stopAllAudioSources);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  // Expose the API wrapper for reuse / debugging (mirrors image_studio.js's
  // OfflineAI.imageStudioApi convention). The page wiring above is self-contained.
  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.audioStudioApi = audioStudioApi;
})(window);
