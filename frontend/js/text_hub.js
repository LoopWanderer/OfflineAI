/*
 * text_hub.js -- the Text Hub page: four-card routing shell (Task 1.1).
 *
 * Drives frontend/pages/text_hub.html against
 * backend/products/text_hub/service.py:
 *
 *   GET  /api/text_hub/personas    -> [{id, label, description}] (the chips)
 *   POST /api/text_hub/chat/persona {persona} -> {persona, label, ..., message}
 *   POST /api/text_hub/chat        {message, persona, images, use_kb} -> SSE
 *                                   token stream (see wireChat / stream.js) --
 *                                   session-aware, persona-framed; grounded on
 *                                   the KB only with "Use Knowledge Base" on
 *                                   (Tasks 1.2/1.3; toggle added 2026-12-08).
 *   GET/POST /api/text_hub/attachments/{chat|essay}, DELETE .../{id}
 *                                   -- files attached straight to the Chatbot
 *                                   or the Essay Writer (session-only).
 *   POST /api/text_hub/translate/start   {text, source_lang, target_lang, register}
 *                                   -> a job; its result: {translated_text, source_lang,
 *                                       target_lang} (no Knowledge Base).
 *   POST /api/text_hub/novel       {premise, genre, target_chapters,
 *                                    words_per_chapter, style_notes} -> a JOB.
 *                                   A novel is drafted chapter by chapter with
 *                                   a story bible + rolling summaries + draft
 *                                   retrieval (Task 1.6), so this returns
 *                                   immediately and the page polls getJob()
 *                                   for chapter/scene progress and the
 *                                   assembled draft (checkpointed: a poll
 *                                   mid-run can read/download the draft-so-far).
 *   POST /api/text_hub/essay       {topic, essay_type, target_words, tone,
 *                                    extra_instructions, use_kb} -> a JOB (outline ->
 *                                   per-section generation -> assembly, Task
 *                                   1.5); polled via getJob().
 *
 * Opening this page loads no models (01_PROJECT_DESIGN.md "When models load
 * and unload" -- the lazy-load rule): clicking a card only toggles which
 * `.hub-view` is visible; nothing is fetched until a form is submitted or a
 * chat message is sent.
 *
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  // -------------------------------------------------------------------------
  // Fetch helper (mirrors api.js / kb.js's error convention: surface the
  // FastAPI `detail` when present).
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
      const error = new Error(
        `${(options && options.method) || "GET"} ${path} failed: ${response.status} ${detail}`
      );
      error.status = response.status;
      error.detail = detail;
      throw error;
    }
    return response.json();
  }

  /** A refusal or failure the server explains in plain words (409: an essay or
   *  novel is being written, KI-014; 500/503: a revision failed, KI-016) is
   *  shown as it is, without the request's path and number. */
  function plainMessage(err) {
    return [409, 500, 503].includes(err.status) && err.detail ? err.detail : err.message;
  }

  function postJSON(path, payload) {
    return requestJSON(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  const textHubApi = {
    /** GET /api/text_hub/personas -> [{id, label, description}] (the chips). */
    getPersonas() {
      return requestJSON("/api/text_hub/personas");
    },
    /**
     * POST /api/text_hub/chat/persona -> {persona, label, description, cleared,
     * turns_cleared, message}. Selecting or unselecting a persona CLEARS the
     * chat session server-side (one persona at a time; null == general).
     */
    selectPersona(persona) {
      return postJSON("/api/text_hub/chat/persona", { persona: persona });
    },
    /** POST /api/text_hub/chat -> SSE token stream (see wireChat / stream.js). */
    // (streamed via OfflineAI.streamChat against "/api/text_hub/chat")
    /**
     * POST /api/text_hub/translate/start -> a JOB (KI-190): its `result` is
     * {translated_text, source_lang, target_lang, notes} and grows part by part.
     * Translation does not use the Knowledge Base.
     */
    translate(payload) {
      return postJSON("/api/text_hub/translate/start", payload);
    },
    /**
     * POST /api/text_hub/novel -> a JOB ({id, status, stage, phase, current,
     * total, sections, result, ...}). A novel is drafted chapter by chapter
     * (Task 1.6), so this returns immediately and the page polls getJob(); the
     * job is CHECKPOINTED, so `result` grows (and is downloadable) after every
     * finished chapter.
     */
    novel(payload) {
      return postJSON("/api/text_hub/novel", payload);
    },
    /**
     * POST /api/text_hub/essay -> a JOB ({id, status, stage, phase, current,
     * total, sections, result, ...}). An essay is drafted section by section
     * (Task 1.5), so this returns immediately and the page polls getJob().
     */
    essay(payload) {
      return postJSON("/api/text_hub/essay", payload);
    },
    /** GET /api/text_hub/job/{id} -> the job's live progress + result. */
    getJob(jobId) {
      return requestJSON(`/api/text_hub/job/${encodeURIComponent(jobId)}`);
    },
    /**
     * POST /api/text_hub/essay/{id}/revise -> the updated job. Regenerates a
     * SINGLE section (1-based `section_index`) against `instruction`, reusing
     * the resident model; returns the finished job synchronously.
     */
    reviseEssay(jobId, payload) {
      return postJSON(`/api/text_hub/essay/${encodeURIComponent(jobId)}/revise`, payload);
    },
    /**
     * Files attached straight to the Chatbot ("chat") or the Essay Writer
     * ("essay"). Each call returns {scope, attachments: [{id, name, kind,
     * size_bytes, chars, approx_tokens, truncated, pages, preview}], ...}.
     */
    listAttachments(scope) {
      return requestJSON(`/api/text_hub/attachments/${encodeURIComponent(scope)}`);
    },
    addAttachments(scope, files) {
      const form = new FormData();
      Array.from(files).forEach((file) => form.append("files", file, file.name));
      return requestJSON(`/api/text_hub/attachments/${encodeURIComponent(scope)}`, {
        method: "POST",
        body: form,
      });
    },
    removeAttachment(scope, attachmentId) {
      return requestJSON(
        `/api/text_hub/attachments/${encodeURIComponent(scope)}/${encodeURIComponent(attachmentId)}`,
        { method: "DELETE" }
      );
    },
  };

  // -------------------------------------------------------------------------
  // Attached files (Chatbot + Essay Writer, 2026-12-08). One small widget per
  // feature: an "Attach files" picker and a chip per attached file with a
  // remove button. The server parses each file once and keeps it for the
  // session; listing loads no model.
  // -------------------------------------------------------------------------

  function formatBytes(bytes) {
    if (bytes >= 1024 * 1024) {
      return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }
    if (bytes >= 1024) {
      return Math.round(bytes / 1024) + " KB";
    }
    return bytes + " B";
  }

  function wireAttachments(scope, ids) {
    const input = document.getElementById(ids.input);
    const list = document.getElementById(ids.list);
    const error = document.getElementById(ids.error);
    if (!input || !list) {
      return null;
    }
    const button = input.closest("label");
    let current = [];

    function showError(message) {
      if (!error) {
        return;
      }
      error.textContent = message || "";
      error.hidden = !message;
    }

    function render(attachments) {
      current = attachments || [];
      list.innerHTML = "";
      current.forEach((item) => {
        const chip = document.createElement("span");
        chip.className = "attached-file";
        chip.title = item.preview || item.name;
        const name = document.createElement("span");
        name.className = "attached-file-name";
        name.textContent = (item.kind === "image" ? "🖼 " : "") + item.name;
        const meta = document.createElement("span");
        meta.className = "attached-file-meta";
        let metaText = formatBytes(item.size_bytes || 0);
        if (item.kind === "document") {
          metaText = "~" + (item.approx_tokens || 0).toLocaleString() + " tokens";
          if (item.pages) {
            metaText += ", " + item.pages + " pp";
          }
          if (item.truncated) {
            metaText += ", cut";
          }
        }
        meta.textContent = metaText;
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "attached-file-remove";
        remove.textContent = "×";
        remove.title = "Remove " + item.name;
        remove.setAttribute("aria-label", "Remove " + item.name);
        remove.addEventListener("click", async () => {
          remove.disabled = true;
          try {
            const body = await textHubApi.removeAttachment(scope, item.id);
            showError("");
            render(body.attachments);
          } catch (err) {
            remove.disabled = false;
            showError(err.message);
          }
        });
        chip.append(name, meta, remove);
        list.appendChild(chip);
      });
    }

    input.addEventListener("change", async () => {
      const files = Array.from(input.files || []);
      input.value = "";
      if (!files.length) {
        return;
      }
      if (button) {
        button.classList.add("is-busy");
      }
      showError("");
      try {
        const body = await textHubApi.addAttachments(scope, files);
        render(body.attachments);
      } catch (err) {
        showError(err.message);
        // Some files of the batch may have been attached before the failure.
        textHubApi.listAttachments(scope).then((body) => render(body.attachments)).catch(() => {});
      } finally {
        if (button) {
          button.classList.remove("is-busy");
        }
      }
    });

    // Pure data (no model loads): reflect what the session already holds.
    textHubApi
      .listAttachments(scope)
      .then((body) => render(body.attachments))
      .catch((err) => console.error(`text_hub: could not list ${scope} attachments`, err));

    return {
      count: () => current.length,
    };
  }

  // -------------------------------------------------------------------------
  // Card / view switching -- pure client-side, no fetch.
  // -------------------------------------------------------------------------

  function wireNav() {
    const cards = Array.from(document.querySelectorAll(".hub-card"));
    const views = new Map(
      Array.from(document.querySelectorAll(".hub-view")).map((view) => [view.dataset.view, view])
    );

    function activate(name) {
      for (const card of cards) {
        const isActive = card.dataset.view === name;
        card.classList.toggle("is-active", isActive);
        card.setAttribute("aria-pressed", String(isActive));
      }
      for (const [viewName, view] of views) {
        view.hidden = viewName !== name;
      }
    }

    for (const card of cards) {
      card.addEventListener("click", () => activate(card.dataset.view));
    }
  }

  // -------------------------------------------------------------------------
  // Chatbot view -- personas + session-aware SSE streaming + image drop
  // (Task 1.2). Rules (01_PROJECT_DESIGN.md §3.2): one persona at a time;
  // none selected == general; unselecting a persona returns to general;
  // SWITCHING PERSONA CLEARS THE SESSION (server via /chat/persona, and the
  // visible chat here) with a "session cleared" affordance. The first
  // message lazy-loads the VLM; replies stream token-by-token; a user can
  // drop image(s) into a message (passed through the VLM memory guard).
  // -------------------------------------------------------------------------

  function addBubble(log, role, text) {
    const bubble = document.createElement("div");
    bubble.className = `bubble bubble-${role}`;
    bubble.textContent = text || "";
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  // A distinct, non-bubble system line -- the "session cleared" affordance.
  function addSystemLine(log, text) {
    const line = document.createElement("div");
    line.className = "chat-system";
    line.textContent = text;
    log.appendChild(line);
    log.scrollTop = log.scrollHeight;
    return line;
  }

  // "grounded on: X" chips (Task 1.3): the Knowledge-Base sources an answer
  // was grounded on (only with "Use Knowledge Base" on), and -- with the
  // label "read:" -- the attached files it drew on. An empty/absent list
  // renders nothing. Deduped by name so one document that contributed several
  // chunks shows once. Returns the built row, or null when there is nothing
  // to show.
  function buildGroundingChipsRow(sources, labelText) {
    if (!sources || !sources.length) {
      return null;
    }
    const wrap = document.createElement("div");
    wrap.className = "grounded-chips";
    const label = document.createElement("span");
    label.className = "grounded-chips-label";
    label.textContent = labelText || "grounded on:";
    wrap.appendChild(label);
    const seen = new Set();
    let any = false;
    sources.forEach((source) => {
      if (!source || !source.name || seen.has(source.name)) {
        return;
      }
      seen.add(source.name);
      any = true;
      const chip = document.createElement("span");
      chip.className = "grounded-chip";
      let text = source.name;
      if (source.detail) {
        text += " · " + source.detail; // middot
      }
      if (source.has_media) {
        text += " 🖼"; // framed picture -- the actual image was attached
      }
      chip.textContent = text;
      chip.title =
        (source.media_type || "text") +
        (typeof source.score === "number" ? " · score " + source.score : "");
      wrap.appendChild(chip);
    });
    return any ? wrap : null;
  }

  // Chat: insert a NEW chip row just above `beforeEl` -- the chat log only
  // grows, so each streamed reply gets its own row inserted in place.
  function renderGroundingChips(beforeEl, sources, labelText) {
    const row = buildGroundingChipsRow(sources, labelText);
    if (!beforeEl || !row) {
      return;
    }
    beforeEl.parentNode.insertBefore(row, beforeEl);
    beforeEl.parentNode.scrollTop = beforeEl.parentNode.scrollHeight;
  }

  // Service views (Essay): `container` is a single REUSED slot in the result
  // panel -- clear and repopulate it on every submission instead of
  // accumulating a new row per request. `fileNames` are the attached files
  // the result drew on (a second "read:" row).
  function renderGroundingChipsInto(container, sources, fileNames) {
    if (!container) {
      return;
    }
    container.innerHTML = "";
    const rows = [
      buildGroundingChipsRow(sources),
      buildGroundingChipsRow((fileNames || []).map((name) => ({ name: name })), "read:"),
    ].filter(Boolean);
    rows.forEach((row) => container.appendChild(row));
    container.hidden = rows.length === 0;
  }

  function wireChat() {
    const log = document.getElementById("chat-log");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("chat-input");
    const send = document.getElementById("chat-send");
    const chips = document.getElementById("persona-chips");
    const attachStrip = document.getElementById("chat-attachments");
    const fileInput = document.getElementById("chat-image-input");
    const useKb = document.getElementById("chat-use-kb");
    if (!log || !form || !input || !send) {
      return;
    }
    wireAttachments("chat", {
      input: "chat-file-input",
      list: "chat-files",
      error: "chat-files-error",
    });

    // The one selected persona id (null == general) and the images queued
    // for the NEXT message (base64 data: URLs from FileReader).
    let selectedPersona = null;
    let pendingImages = [];

    // Abort the in-flight stream when the page goes away so the server sees
    // the disconnect and stops generating (the Phase-0 disconnect contract).
    let controller = null;
    global.addEventListener("pagehide", () => {
      if (controller) {
        controller.abort();
      }
    });

    // ---- persona chips ------------------------------------------------------

    function renderChips(personas) {
      if (!chips) {
        return;
      }
      chips.innerHTML = "";
      personas.forEach((p) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "persona-chip";
        chip.dataset.persona = p.id;
        chip.textContent = p.label;
        chip.title = p.description;
        chip.setAttribute("aria-pressed", "false");
        chip.addEventListener("click", () => onPersonaClick(p.id));
        chips.appendChild(chip);
      });
    }

    function paintChips() {
      if (!chips) {
        return;
      }
      chips.querySelectorAll(".persona-chip").forEach((chip) => {
        const active = chip.dataset.persona === selectedPersona;
        chip.classList.toggle("is-active", active);
        chip.setAttribute("aria-pressed", String(active));
      });
    }

    async function onPersonaClick(personaId) {
      // One at a time; clicking the active chip again unselects -> general.
      const next = selectedPersona === personaId ? null : personaId;
      selectedPersona = next;
      paintChips();
      // Abort any in-flight reply -- its history is about to be cleared.
      if (controller) {
        controller.abort();
      }
      try {
        const result = await textHubApi.selectPersona(next);
        // Clear the VISIBLE chat and show the "session cleared" affordance.
        log.innerHTML = "";
        clearAttachments();
        addSystemLine(log, result.message);
      } catch (err) {
        console.error("text_hub: persona select failed", err);
        addSystemLine(log, `[error] could not switch persona: ${err.message}`);
      } finally {
        input.focus();
      }
    }

    // ---- image attachments --------------------------------------------------

    function clearAttachments() {
      pendingImages = [];
      if (attachStrip) {
        attachStrip.innerHTML = "";
        attachStrip.hidden = true;
      }
    }

    function renderAttachments() {
      if (!attachStrip) {
        return;
      }
      attachStrip.innerHTML = "";
      pendingImages.forEach((dataUrl, index) => {
        const thumb = document.createElement("span");
        thumb.className = "chat-attachment";
        const img = document.createElement("img");
        img.src = dataUrl;
        img.alt = `Attachment ${index + 1}`;
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "chat-attachment-remove";
        remove.setAttribute("aria-label", "Remove image");
        remove.textContent = "×"; // ×
        remove.addEventListener("click", () => {
          pendingImages.splice(index, 1);
          renderAttachments();
        });
        thumb.appendChild(img);
        thumb.appendChild(remove);
        attachStrip.appendChild(thumb);
      });
      attachStrip.hidden = pendingImages.length === 0;
    }

    // The VLM memory guard caps a prompt at 4 images (config.VLM_MAX_IMAGES_
    // PER_PROMPT); mirror that here so we never queue more than the server
    // will accept.
    const MAX_IMAGES = 4;

    function addImageFiles(files) {
      Array.from(files || []).forEach((file) => {
        if (!file || !file.type || file.type.indexOf("image/") !== 0) {
          return;
        }
        if (pendingImages.length >= MAX_IMAGES) {
          addSystemLine(log, `Only ${MAX_IMAGES} images per message are allowed.`);
          return;
        }
        const reader = new FileReader();
        reader.onload = () => {
          if (pendingImages.length < MAX_IMAGES) {
            pendingImages.push(reader.result);
            renderAttachments();
          }
        };
        reader.readAsDataURL(file);
      });
    }

    if (fileInput) {
      fileInput.addEventListener("change", () => {
        addImageFiles(fileInput.files);
        fileInput.value = ""; // allow re-selecting the same file
      });
    }

    // Drag-and-drop onto the chat log, and paste-an-image into the input.
    ["dragover", "drop"].forEach((type) => {
      log.addEventListener(type, (event) => {
        event.preventDefault();
        if (type === "dragover") {
          log.classList.add("chat-log-dragover");
        } else {
          log.classList.remove("chat-log-dragover");
          if (event.dataTransfer && event.dataTransfer.files) {
            addImageFiles(event.dataTransfer.files);
          }
        }
      });
    });
    log.addEventListener("dragleave", () => log.classList.remove("chat-log-dragover"));
    input.addEventListener("paste", (event) => {
      const items = event.clipboardData && event.clipboardData.items;
      if (!items) {
        return;
      }
      const files = [];
      for (const item of items) {
        if (item.kind === "file" && item.type.indexOf("image/") === 0) {
          const file = item.getAsFile();
          if (file) {
            files.push(file);
          }
        }
      }
      if (files.length) {
        addImageFiles(files);
      }
    });

    // ---- streaming a turn ---------------------------------------------------

    async function onSubmit(event) {
      event.preventDefault();
      const message = input.value.trim();
      const images = pendingImages.slice();
      if ((!message && images.length === 0) || send.disabled) {
        return;
      }

      // User bubble: the text plus any attached image thumbnails.
      const userBubble = addBubble(log, "user", message);
      if (images.length) {
        const strip = document.createElement("div");
        strip.className = "bubble-images";
        images.forEach((dataUrl) => {
          const img = document.createElement("img");
          img.src = dataUrl;
          img.alt = "Attached image";
          strip.appendChild(img);
        });
        userBubble.appendChild(strip);
      }
      input.value = "";
      clearAttachments();
      send.disabled = true;

      const reply = addBubble(log, "assistant", "");
      reply.classList.add("bubble-streaming");

      controller = new AbortController();
      try {
        await OfflineAI.streamChat({
          url: "/api/text_hub/chat",
          body: {
            message: message,
            persona: selectedPersona,
            images: images.length ? images : undefined,
            use_kb: Boolean(useKb && useKb.checked),
          },
          signal: controller.signal,
          onSources: (sources) => {
            // KB grounding sources arrive before the first token -> render the
            // "grounded on: X" chips just above this reply bubble.
            renderGroundingChips(reply, sources);
          },
          onAttachments: (names) => {
            // The attached files this reply read -> a "read:" chip row.
            renderGroundingChips(reply, names.map((name) => ({ name: name })), "read:");
          },
          onToken: (token, full) => {
            reply.textContent = full;
            log.scrollTop = log.scrollHeight;
          },
          onError: (msg) => {
            reply.classList.add("bubble-error");
            reply.textContent = `[error] ${msg}`;
          },
        });
        if (!reply.textContent) {
          reply.textContent = "[no reply]";
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          // page closing / persona switched -- nothing to show
        } else {
          console.error("text_hub: chat stream failed", err);
          reply.classList.add("bubble-error");
          reply.textContent = `[error] ${err.message}`;
        }
      } finally {
        reply.classList.remove("bubble-streaming");
        controller = null;
        send.disabled = false;
        input.focus();
      }
    }

    form.addEventListener("submit", onSubmit);

    // Load the persona chips (loads no model -- pure data).
    textHubApi
      .getPersonas()
      .then(renderChips)
      .catch((err) => console.error("text_hub: could not load personas", err));
  }

  // -------------------------------------------------------------------------
  // Service-style views (Translation / Novel / Essay) -- shared form ->
  // submit -> result/error plumbing, keyed by each view's id prefix.
  // -------------------------------------------------------------------------

  function showResult(prefix, text) {
    document.getElementById(`${prefix}-error`).hidden = true;
    document.getElementById(`${prefix}-output`).textContent = text;
    document.getElementById(`${prefix}-result`).hidden = false;
  }

  function showError(prefix, message) {
    const error = document.getElementById(`${prefix}-error`);
    error.textContent = message;
    error.hidden = false;
    document.getElementById(`${prefix}-result`).hidden = true;
  }

  function numberOrNull(value) {
    if (value === "" || value === null || value === undefined) {
      return null;
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  function textOrNull(value) {
    const trimmed = (value || "").trim();
    return trimmed || null;
  }

  // -------------------------------------------------------------------------
  // Translation view (Task 1.4) -- a job (KI-190): submit -> poll GET /job/{id},
  // showing which part is being translated and the translation so far.
  // -------------------------------------------------------------------------

  const TRANSLATE_POLL_INTERVAL_MS = 500;

  function wireTranslate() {
    const form = document.getElementById("translate-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("translate-submit");
    const progress = document.getElementById("translate-progress");
    const phaseEl = document.getElementById("translate-phase");
    const fillEl = document.getElementById("translate-progress-fill");
    const notesEl = document.getElementById("translate-notes");
    let pollTimer = null;

    // What the AI still got wrong after it was asked again (KI-185).
    function renderNotes(notes) {
      notesEl.replaceChildren(...(notes || []).map((note) => {
        const line = document.createElement("div");
        line.textContent = note;
        return line;
      }));
      notesEl.hidden = !notesEl.childElementCount;
    }

    function finish(message) {
      progress.hidden = true;
      submit.disabled = false;
      if (message) {
        const error = document.getElementById("translate-error");
        error.textContent = message; // what was translated until then stays
        error.hidden = false;
      }
    }

    function show(job) {
      phaseEl.textContent = job.phase || "Translating";
      const done = (job.sections || []).filter((s) => s.status === "done").length;
      fillEl.style.width = (job.total > 1 ? Math.max(4, Math.round((done / job.total) * 100)) : 6) + "%";
      if (job.result) {
        showResult("translate", job.result.translated_text);
        renderNotes(job.result.notes);
      }
      if (job.status === "running" || job.status === "pending") {
        pollTimer = setTimeout(() => poll(job.id), TRANSLATE_POLL_INTERVAL_MS);
      } else {
        finish(job.status === "complete" ? "" : job.error || "The translation stopped.");
      }
    }

    async function poll(jobId) {
      try {
        show(await textHubApi.getJob(jobId));
      } catch (err) {
        console.error("text_hub: translation poll failed", err);
        finish(plainMessage(err));
      }
    }

    global.addEventListener("pagehide", () => clearTimeout(pollTimer));

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = document.getElementById("translate-text").value.trim();
      if (!text) {
        return;
      }
      clearTimeout(pollTimer);
      submit.disabled = true;
      document.getElementById("translate-error").hidden = true;
      document.getElementById("translate-result").hidden = true;
      renderNotes([]);
      phaseEl.textContent = "Starting…";
      fillEl.style.width = "4%";
      progress.hidden = false;
      try {
        const job = await textHubApi.translate({
          text: text,
          source_lang: document.getElementById("translate-source").value,
          target_lang: document.getElementById("translate-target").value,
          register: textOrNull(document.getElementById("translate-register").value),
        });
        global.OfflineAI.showCancel(progress, job.id);
        show(job);
      } catch (err) {
        console.error("text_hub: translate failed", err);
        finish(plainMessage(err));
      }
    });
  }

  // -------------------------------------------------------------------------
  // Novel Writer view (Task 1.6) -- an ASYNC, CHECKPOINTED JOB. Submit ->
  // POST /novel returns a job -> poll GET /job/{id}, showing which chapter/
  // scene is being written -> render the assembled draft (with the story
  // bible, grounding chips, and download-as-.md/.txt). The draft is wiped on
  // exit, so the view carries a persistent "download to keep it" warning.
  // -------------------------------------------------------------------------

  const NOVEL_POLL_INTERVAL_MS = 700;

  function wireNovel() {
    const form = document.getElementById("novel-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("novel-submit");
    const progress = document.getElementById("novel-progress");
    const phaseEl = document.getElementById("novel-phase");
    const fillEl = document.getElementById("novel-progress-fill");
    const planEl = document.getElementById("novel-plan");
    const resultBox = document.getElementById("novel-result");
    const titleEl = document.getElementById("novel-title");
    const bodyEl = document.getElementById("novel-output");
    const wordcountEl = document.getElementById("novel-wordcount");
    const bibleEl = document.getElementById("novel-bible");
    const bibleSummaryEl = document.getElementById("novel-bible-summary");
    const bibleBodyEl = document.getElementById("novel-bible-body");
    const downloadMd = document.getElementById("novel-download-md");
    const downloadTxt = document.getElementById("novel-download-txt");
    const copyBtn = document.getElementById("novel-copy-btn");
    const notesEl = document.getElementById("novel-notes");

    let pollTimer = null;
    let currentJobId = null;
    let lastResult = null;

    // Where the plan isn't the AI's own (KI-200): from the moment it is known.
    function renderNotes(job) {
      const notes = (job && job.meta && job.meta.notes) || [];
      notesEl.textContent = notes.join(" ");
      notesEl.hidden = notes.length === 0;
    }

    function stopPolling() {
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
    }
    global.addEventListener("pagehide", stopPolling);

    // ---- progress rendering (chapters are the plan items) -------------------

    function renderProgress(job) {
      phaseEl.textContent = job.phase || "Working…";
      const total = job.total || 0;
      const done = (job.sections || []).filter((s) => s.status === "done").length;
      const pct = total > 0 ? Math.round((done / total) * 100) : 6;
      fillEl.style.width = pct + "%";
      planEl.innerHTML = "";
      (job.sections || []).forEach((section) => {
        const li = document.createElement("li");
        li.className = "essay-plan-item essay-plan-" + section.status;
        const mark = document.createElement("span");
        mark.className = "essay-plan-mark";
        mark.textContent =
          section.status === "done" ? "✓" : section.status === "writing" ? "✎" : "·";
        const label = document.createElement("span");
        label.className = "essay-plan-label";
        label.textContent = section.heading;
        li.appendChild(mark);
        li.appendChild(label);
        planEl.appendChild(li);
      });
    }

    // ---- story bible rendering ----------------------------------------------

    function renderBible(bible, result) {
      if (!bible) {
        bibleEl.hidden = true;
        return;
      }
      bibleSummaryEl.textContent =
        `— ${(bible.characters || []).length} characters, ` +
        `${bible.resolved_threads || 0}/${(bible.threads || []).length} threads resolved, ` +
        `updated ${bible.revision || 0}×`;
      bibleBodyEl.innerHTML = "";
      const section = (title, items, render) => {
        if (!items || !items.length) {
          return;
        }
        const h = document.createElement("h5");
        h.textContent = title;
        bibleBodyEl.appendChild(h);
        const ul = document.createElement("ul");
        items.forEach((item) => {
          const li = document.createElement("li");
          render(li, item);
          ul.appendChild(li);
        });
        bibleBodyEl.appendChild(ul);
      };
      section("Characters", bible.characters, (li, c) => {
        li.textContent = c.role ? `${c.name} — ${c.role}` : c.name;
      });
      section("Settings", bible.settings, (li, s) => {
        li.textContent = s.name;
      });
      section("Timeline", bible.timeline, (li, e) => {
        li.textContent = e.chapter ? `Ch.${e.chapter}: ${e.label}` : e.label;
      });
      section("Plot threads", bible.threads, (li, t) => {
        li.className =
          t.status === "resolved" ? "novel-bible-thread-resolved" : "novel-bible-thread-open";
        li.textContent =
          t.status === "resolved"
            ? `${t.description} (resolved ch.${t.resolved_chapter}${t.answer ? `: ${t.answer}` : ""})` +
              (t.evidence ? ` — in the text: “${t.evidence.replace(/^["“”]+|["“”]+$/g, "")}”` : "")
            : `${t.description} (open)`;
      });
      // A book that isn't finished, or was stopped: what was planned for the rest (KI-237).
      const planned = result.complete || !result.plan ? [] : result.plan.chapters || [];
      section("Planned, not written yet", planned.slice((result.chapters || []).length), (li, c) => {
        li.textContent =
          `Chapter ${c.number}${c.title && c.title !== `Chapter ${c.number}` ? `: ${c.title}` : ""} — ${c.arc}`;
      });
      bibleEl.hidden = false;
    }

    // ---- result rendering ---------------------------------------------------

    function renderChapters(result) {
      bodyEl.innerHTML = "";
      (result.chapters || []).forEach((chapter) => {
        const h = document.createElement("h4");
        h.className = "essay-section-heading";
        const label =
          chapter.title && chapter.title !== `Chapter ${chapter.index}`
            ? `Chapter ${chapter.index}: ${chapter.title}`
            : `Chapter ${chapter.index}`;
        h.textContent = label;
        bodyEl.appendChild(h);
        String(chapter.text || "")
          .split(/\n{2,}/)
          .forEach((para) => {
            const p = document.createElement("p");
            p.className = "essay-paragraph";
            p.textContent = para.trim();
            if (p.textContent) {
              bodyEl.appendChild(p);
            }
          });
      });
    }

    function renderResult(result) {
      lastResult = result;
      titleEl.textContent = result.title || "Draft";
      const words = result.word_count != null ? `${result.word_count} words` : "";
      const chapters = result.chapter_count != null ? `${result.chapter_count} ch.` : "";
      wordcountEl.textContent = [chapters, words].filter(Boolean).join(" · ");
      renderBible(result.story_bible, result);
      renderChapters(result);
      resultBox.hidden = false;
    }

    // ---- polling ------------------------------------------------------------

    function handleTerminal(job) {
      submit.disabled = false;
      if ((job.status === "complete" || job.result) && job.result) {
        phaseEl.textContent = job.phase || "Done";
        fillEl.style.width = "100%";
        if (job.status !== "complete") { // a draft so far: say why it ends there
          showError("novel", job.error || "The novel was stopped.");
        }
        renderResult(job.result); // last: an error hides the result
        progress.hidden = true;
      } else if (job.status === "error") {
        showError("novel", job.error || "novel generation failed");
        progress.hidden = true;
      } else if (job.status === "cancelled") {
        if (job.error) {
          showError("novel", job.error); // why it was stopped
        }
        progress.hidden = true;
      }
    }

    async function poll() {
      pollTimer = null;
      if (!currentJobId) {
        return;
      }
      try {
        const job = await textHubApi.getJob(currentJobId);
        renderNotes(job);
        if (job.status === "running" || job.status === "pending") {
          renderProgress(job);
          // Checkpointed: show the draft-so-far as chapters complete, without
          // hiding the live progress.
          if (job.result) {
            renderResult(job.result);
          }
          pollTimer = setTimeout(poll, NOVEL_POLL_INTERVAL_MS);
        } else {
          handleTerminal(job);
        }
      } catch (err) {
        console.error("text_hub: novel poll failed", err);
        showError("novel", err.message);
        submit.disabled = false;
      }
    }

    // ---- submit -------------------------------------------------------------

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const premise = document.getElementById("novel-premise").value.trim();
      if (!premise) {
        return;
      }
      stopPolling();
      submit.disabled = true;
      document.getElementById("novel-error").hidden = true;
      resultBox.hidden = true;
      bibleEl.hidden = true;
      const previous = lastResult;
      lastResult = null;
      renderNotes(null);
      phaseEl.textContent = "Building the story bible…";
      fillEl.style.width = "6%";
      planEl.innerHTML = "";
      progress.hidden = false;
      try {
        const job = await textHubApi.novel({
          premise: premise,
          genre: textOrNull(document.getElementById("novel-genre").value),
          target_chapters: numberOrNull(document.getElementById("novel-chapters").value),
          words_per_chapter: numberOrNull(document.getElementById("novel-words").value),
          style_notes: textOrNull(document.getElementById("novel-style").value),
        });
        currentJobId = job.id;
        global.OfflineAI.showCancel(progress, job.id);
        if (job.status === "running" || job.status === "pending") {
          renderProgress(job);
          pollTimer = setTimeout(poll, NOVEL_POLL_INTERVAL_MS);
        } else {
          handleTerminal(job);
        }
      } catch (err) {
        console.error("text_hub: novel failed", err);
        showError("novel", plainMessage(err));
        progress.hidden = true;
        submit.disabled = false;
        if (err.status === 409 && previous) {
          renderResult(previous); // nothing was started: the last novel stays
        }
      }
    });

    // ---- downloads ----------------------------------------------------------

    if (downloadMd) {
      downloadMd.addEventListener("click", () => {
        if (lastResult) {
          downloadText(slugify(lastResult.title) + ".md", lastResult.draft_markdown, "text/markdown;charset=utf-8");
        }
      });
    }
    if (downloadTxt) {
      downloadTxt.addEventListener("click", () => {
        if (lastResult) {
          downloadText(slugify(lastResult.title) + ".txt", lastResult.draft_text, "text/plain;charset=utf-8");
        }
      });
    }
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        if (!lastResult) {
          return;
        }
        try {
          await navigator.clipboard.writeText(lastResult.draft_markdown || "");
          const original = copyBtn.textContent;
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            copyBtn.textContent = original;
          }, 1200);
        } catch (err) {
          console.error("text_hub: novel copy failed", err);
        }
      });
    }
  }

  // -------------------------------------------------------------------------
  // Essay Writer view (Task 1.5) -- an ASYNC JOB, not a one-shot request.
  // Submit -> POST /essay returns a job -> poll GET /job/{id}, showing which
  // section is being written -> render the finished essay with grounding
  // chips, a download-as-.txt/.md button, and a "revise one section" control.
  // -------------------------------------------------------------------------

  // How often to poll a running essay job (ms). The backend paces mock-mode
  // section generation so these polls actually catch intermediate states.
  const ESSAY_POLL_INTERVAL_MS = 600;

  function slugify(text) {
    return (
      (text || "document")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .slice(0, 60) || "document"
    );
  }

  // Trigger a client-side download of `text` as `filename` (no backend round
  // trip -- the assembled .md/.txt already rides in the job result).
  function downloadText(filename, text, mime) {
    const blob = new Blob([text], { type: mime || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  function wireEssay() {
    const form = document.getElementById("essay-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("essay-submit");
    const progress = document.getElementById("essay-progress");
    const phaseEl = document.getElementById("essay-phase");
    const fillEl = document.getElementById("essay-progress-fill");
    const planEl = document.getElementById("essay-plan");
    const resultBox = document.getElementById("essay-result");
    const titleEl = document.getElementById("essay-title");
    const bodyEl = document.getElementById("essay-output");
    const wordcountEl = document.getElementById("essay-wordcount");
    const chipsSlot = document.getElementById("essay-grounded-chips");
    const useKb = document.getElementById("essay-use-kb");
    wireAttachments("essay", {
      input: "essay-file-input",
      list: "essay-files",
      error: "essay-files-error",
    });
    const reviseSelect = document.getElementById("essay-revise-section");
    const reviseInstruction = document.getElementById("essay-revise-instruction");
    const reviseBtn = document.getElementById("essay-revise-btn");
    const reviseError = document.getElementById("essay-revise-error");
    const downloadMd = document.getElementById("essay-download-md");
    const downloadTxt = document.getElementById("essay-download-txt");
    const copyBtn = document.getElementById("essay-copy-btn");

    let pollTimer = null;
    let currentJobId = null;
    let lastResult = null; // the essay payload from the most recent complete/revised job

    function stopPolling() {
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
    }

    // Abandon any in-flight essay when the page goes away.
    global.addEventListener("pagehide", stopPolling);

    // ---- progress rendering -------------------------------------------------

    function renderProgress(job) {
      phaseEl.textContent = job.phase || "Working…";
      const total = job.total || 0;
      const done = (job.sections || []).filter((s) => s.status === "done").length;
      // A little headroom before the outline is known (total 0) so the bar
      // isn't stuck at 0 during "planning the outline".
      const pct = total > 0 ? Math.round((done / total) * 100) : 8;
      fillEl.style.width = pct + "%";
      planEl.innerHTML = "";
      (job.sections || []).forEach((section) => {
        const li = document.createElement("li");
        li.className = "essay-plan-item essay-plan-" + section.status;
        const mark = document.createElement("span");
        mark.className = "essay-plan-mark";
        mark.textContent =
          section.status === "done" ? "✓" : section.status === "writing" ? "✎" : "·";
        const label = document.createElement("span");
        label.className = "essay-plan-label";
        label.textContent = section.heading;
        li.appendChild(mark);
        li.appendChild(label);
        planEl.appendChild(li);
      });
    }

    // ---- result rendering ---------------------------------------------------

    function renderEssayBody(result) {
      bodyEl.innerHTML = "";
      (result.sections || []).forEach((section) => {
        const h = document.createElement("h4");
        h.className = "essay-section-heading";
        h.textContent = section.heading;
        bodyEl.appendChild(h);
        // Preserve paragraph breaks within a section.
        String(section.text || "")
          .split(/\n{2,}/)
          .forEach((para) => {
            const p = document.createElement("p");
            p.className = "essay-paragraph";
            p.textContent = para.trim();
            if (p.textContent) {
              bodyEl.appendChild(p);
            }
          });
      });
    }

    function populateReviseSections(result) {
      reviseSelect.innerHTML = "";
      (result.sections || []).forEach((section) => {
        const opt = document.createElement("option");
        opt.value = String(section.index);
        opt.textContent = `${section.index}. ${section.heading}`;
        reviseSelect.appendChild(opt);
      });
    }

    function renderResult(result) {
      lastResult = result;
      titleEl.textContent = result.title || "Essay";
      const words = result.word_count != null ? `${result.word_count} words` : "";
      wordcountEl.textContent = words;
      renderGroundingChipsInto(chipsSlot, result.sources, result.attachments_used);
      renderEssayBody(result);
      populateReviseSections(result);
      progress.hidden = true;
      resultBox.hidden = false;
    }

    // ---- polling a running job ----------------------------------------------

    function handleTerminal(job) {
      submit.disabled = false;
      if (job.status === "complete" && job.result) {
        phaseEl.textContent = job.phase || "Done";
        fillEl.style.width = "100%";
        renderResult(job.result);
      } else if (job.status === "error") {
        showError("essay", job.error || "essay generation failed");
        progress.hidden = true;
      } else if (job.status === "cancelled") {
        if (job.error) {
          showError("essay", job.error); // why it was stopped
        }
        progress.hidden = true;
      }
    }

    async function poll() {
      pollTimer = null;
      if (!currentJobId) {
        return;
      }
      try {
        const job = await textHubApi.getJob(currentJobId);
        if (job.status === "running" || job.status === "pending") {
          renderProgress(job);
          pollTimer = setTimeout(poll, ESSAY_POLL_INTERVAL_MS);
        } else {
          handleTerminal(job);
        }
      } catch (err) {
        console.error("text_hub: essay poll failed", err);
        showError("essay", err.message);
        submit.disabled = false;
      }
    }

    // ---- submit -------------------------------------------------------------

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const topic = document.getElementById("essay-topic").value.trim();
      if (!topic) {
        return;
      }
      stopPolling();
      submit.disabled = true;
      document.getElementById("essay-error").hidden = true;
      resultBox.hidden = true;
      reviseError.hidden = true;
      const previous = lastResult;
      lastResult = null;
      // Reset + show the progress view.
      phaseEl.textContent = "Planning the outline…";
      fillEl.style.width = "8%";
      planEl.innerHTML = "";
      progress.hidden = false;
      try {
        const job = await textHubApi.essay({
          topic: topic,
          essay_type: textOrNull(document.getElementById("essay-type").value),
          target_words: numberOrNull(document.getElementById("essay-words").value),
          tone: textOrNull(document.getElementById("essay-tone").value),
          extra_instructions: textOrNull(document.getElementById("essay-instructions").value),
          use_kb: Boolean(useKb && useKb.checked),
        });
        currentJobId = job.id;
        global.OfflineAI.showCancel(progress, job.id);
        if (job.status === "running" || job.status === "pending") {
          renderProgress(job);
          pollTimer = setTimeout(poll, ESSAY_POLL_INTERVAL_MS);
        } else {
          handleTerminal(job);
        }
      } catch (err) {
        console.error("text_hub: essay failed", err);
        showError("essay", plainMessage(err));
        progress.hidden = true;
        submit.disabled = false;
        if (err.status === 409 && previous) {
          renderResult(previous); // nothing was started: the last essay stays
        }
      }
    });

    // ---- downloads ----------------------------------------------------------

    if (downloadMd) {
      downloadMd.addEventListener("click", () => {
        if (lastResult) {
          downloadText(slugify(lastResult.title) + ".md", lastResult.essay_markdown, "text/markdown;charset=utf-8");
        }
      });
    }
    if (downloadTxt) {
      downloadTxt.addEventListener("click", () => {
        if (lastResult) {
          downloadText(slugify(lastResult.title) + ".txt", lastResult.essay_text, "text/plain;charset=utf-8");
        }
      });
    }
    // Copy the assembled Markdown (the rendered HTML body would flatten to
    // run-together text, so copy the canonical .md string instead).
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        if (!lastResult) {
          return;
        }
        try {
          await navigator.clipboard.writeText(lastResult.essay_markdown || "");
          const original = copyBtn.textContent;
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            copyBtn.textContent = original;
          }, 1200);
        } catch (err) {
          console.error("text_hub: essay copy failed", err);
        }
      });
    }

    // ---- revise one section -------------------------------------------------

    reviseBtn.addEventListener("click", async () => {
      if (!currentJobId || !lastResult) {
        return;
      }
      const sectionIndex = numberOrNull(reviseSelect.value);
      const instruction = reviseInstruction.value.trim();
      reviseError.hidden = true;
      if (!sectionIndex) {
        reviseError.textContent = "Pick a section to revise.";
        reviseError.hidden = false;
        return;
      }
      if (!instruction) {
        reviseError.textContent = "Describe how to revise the section.";
        reviseError.hidden = false;
        return;
      }
      reviseBtn.disabled = true;
      const originalLabel = reviseBtn.textContent;
      reviseBtn.textContent = "Revising…";
      try {
        const job = await textHubApi.reviseEssay(currentJobId, {
          section_index: sectionIndex,
          instruction: instruction,
          use_kb: Boolean(useKb && useKb.checked),
        });
        if (job.result) {
          renderResult(job.result);
          reviseInstruction.value = "";
        }
      } catch (err) {
        console.error("text_hub: revise failed", err);
        reviseError.textContent = plainMessage(err);
        reviseError.hidden = false;
      } finally {
        reviseBtn.disabled = false;
        reviseBtn.textContent = originalLabel;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Copy-to-clipboard (shared by every result panel's Copy button).
  // -------------------------------------------------------------------------

  function wireCopyButtons() {
    document.querySelectorAll(".hub-copy-btn").forEach((button) => {
      button.addEventListener("click", async () => {
        const target = document.getElementById(button.dataset.copyTarget);
        if (!target) {
          return;
        }
        try {
          await navigator.clipboard.writeText(target.textContent || "");
          const original = button.textContent;
          button.textContent = "Copied!";
          setTimeout(() => {
            button.textContent = original;
          }, 1200);
        } catch (err) {
          console.error("text_hub: clipboard copy failed", err);
        }
      });
    });
  }

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------

  function init() {
    wireNav();
    wireChat();
    wireTranslate();
    wireNovel();
    wireEssay();
    wireCopyButtons();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  // Expose the API wrapper for reuse / debugging (mirrors kb.js's
  // OfflineAI.kbApi convention). The page wiring above is self-contained.
  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.textHubApi = textHubApi;
})(window);
