/*
 * text_hub.js -- the Text Hub page: four-card routing shell (Task 1.1).
 *
 * Drives frontend/pages/text_hub.html against
 * backend/products/text_hub/service.py:
 *
 *   GET  /api/text_hub/personas    -> [{id, label, description}] (the chips)
 *   POST /api/text_hub/chat/persona {persona} -> {persona, label, ..., message}
 *   POST /api/text_hub/chat        {message, persona, images} -> SSE token
 *                                   stream (see wireChat / stream.js) --
 *                                   session-aware, persona-framed, KB-grounded
 *                                   (Tasks 1.2/1.3).
 *   POST /api/text_hub/translate   {text, source_lang, target_lang, register}
 *                                   -> {translated_text, source_lang,
 *                                       target_lang, sources} -- KB-grounded
 *                                   on any glossary/terminology documents
 *                                   (Task 1.4).
 *   POST /api/text_hub/novel       {premise, genre, target_chapters,
 *                                    words_per_chapter, style_notes} -> {draft}
 *                                   -- still a Task-1.1 STUB (Task 1.6 lands
 *                                   the real longform pipeline).
 *   POST /api/text_hub/essay       {topic, essay_type, target_words, tone,
 *                                    extra_instructions} -> {essay} -- still
 *                                   a Task-1.1 STUB (Task 1.5 lands the real
 *                                   outline -> sections pipeline).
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
     * POST /api/text_hub/translate -> {translated_text, source_lang,
     * target_lang, sources}. `sources` (Task 1.4) lists any Knowledge-Base
     * glossary/terminology documents that steered this translation --
     * empty when the KB had nothing relevant, same automatic-fallback
     * contract as the chatbot's grounding.
     */
    translate(payload) {
      return postJSON("/api/text_hub/translate", payload);
    },
    /** POST /api/text_hub/novel -> {draft}. */
    novel(payload) {
      return postJSON("/api/text_hub/novel", payload);
    },
    /** POST /api/text_hub/essay -> {essay}. */
    essay(payload) {
      return postJSON("/api/text_hub/essay", payload);
    },
  };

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

  // "grounded on: X" chips (Task 1.3 chat / Task 1.4 translate): the
  // Knowledge-Base sources an answer/translation was grounded on. Purely
  // informational (there is NO grounding toggle anywhere -- grounding is
  // automatic); an empty/absent sources list renders nothing (the
  // model-only path is visually identical to before grounding existed).
  // Deduped by source name so one document that contributed several chunks
  // shows once. Returns the built row, or null when there is nothing to show.
  function buildGroundingChipsRow(sources) {
    if (!sources || !sources.length) {
      return null;
    }
    const wrap = document.createElement("div");
    wrap.className = "grounded-chips";
    const label = document.createElement("span");
    label.className = "grounded-chips-label";
    label.textContent = "grounded on:";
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
  function renderGroundingChips(beforeEl, sources) {
    const row = buildGroundingChipsRow(sources);
    if (!beforeEl || !row) {
      return;
    }
    beforeEl.parentNode.insertBefore(row, beforeEl);
    beforeEl.parentNode.scrollTop = beforeEl.parentNode.scrollHeight;
  }

  // Service views (Translation): `container` is a single REUSED slot in the
  // result panel -- clear and repopulate it on every submission instead of
  // accumulating a new row per request.
  function renderGroundingChipsInto(container, sources) {
    if (!container) {
      return;
    }
    container.innerHTML = "";
    const row = buildGroundingChipsRow(sources);
    if (row) {
      container.appendChild(row);
      container.hidden = false;
    } else {
      container.hidden = true;
    }
  }

  function wireChat() {
    const log = document.getElementById("chat-log");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("chat-input");
    const send = document.getElementById("chat-send");
    const chips = document.getElementById("persona-chips");
    const attachStrip = document.getElementById("chat-attachments");
    const fileInput = document.getElementById("chat-image-input");
    if (!log || !form || !input || !send) {
      return;
    }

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
          },
          signal: controller.signal,
          onSources: (sources) => {
            // KB grounding sources arrive before the first token -> render the
            // "grounded on: X" chips just above this reply bubble.
            renderGroundingChips(reply, sources);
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

  function wireTranslate() {
    const form = document.getElementById("translate-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("translate-submit");
    const chipsSlot = document.getElementById("translate-grounded-chips");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = document.getElementById("translate-text").value.trim();
      if (!text) {
        return;
      }
      submit.disabled = true;
      try {
        const result = await textHubApi.translate({
          text: text,
          source_lang: document.getElementById("translate-source").value,
          target_lang: document.getElementById("translate-target").value,
          register: textOrNull(document.getElementById("translate-register").value),
        });
        showResult("translate", result.translated_text);
        // "grounded on: X" chips -- a glossary/terminology document in the
        // Knowledge Base steered this translation (Task 1.4); absent/empty
        // when nothing was relevant (automatic fallback, no toggle).
        renderGroundingChipsInto(chipsSlot, result.sources);
      } catch (err) {
        console.error("text_hub: translate failed", err);
        showError("translate", err.message);
        renderGroundingChipsInto(chipsSlot, null);
      } finally {
        submit.disabled = false;
      }
    });
  }

  function wireNovel() {
    const form = document.getElementById("novel-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("novel-submit");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const premise = document.getElementById("novel-premise").value.trim();
      if (!premise) {
        return;
      }
      submit.disabled = true;
      try {
        const result = await textHubApi.novel({
          premise: premise,
          genre: textOrNull(document.getElementById("novel-genre").value),
          target_chapters: numberOrNull(document.getElementById("novel-chapters").value),
          words_per_chapter: numberOrNull(document.getElementById("novel-words").value),
          style_notes: textOrNull(document.getElementById("novel-style").value),
        });
        showResult("novel", result.draft);
      } catch (err) {
        console.error("text_hub: novel failed", err);
        showError("novel", err.message);
      } finally {
        submit.disabled = false;
      }
    });
  }

  function wireEssay() {
    const form = document.getElementById("essay-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("essay-submit");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const topic = document.getElementById("essay-topic").value.trim();
      if (!topic) {
        return;
      }
      submit.disabled = true;
      try {
        const result = await textHubApi.essay({
          topic: topic,
          essay_type: textOrNull(document.getElementById("essay-type").value),
          target_words: numberOrNull(document.getElementById("essay-words").value),
          tone: textOrNull(document.getElementById("essay-tone").value),
          extra_instructions: textOrNull(document.getElementById("essay-instructions").value),
        });
        showResult("essay", result.essay);
      } catch (err) {
        console.error("text_hub: essay failed", err);
        showError("essay", err.message);
      } finally {
        submit.disabled = false;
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
