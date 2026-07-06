/*
 * text_hub.js -- the Text Hub page: four-card routing shell (Task 1.1).
 *
 * Drives frontend/pages/text_hub.html against the Task 1.1 stub routes
 * (backend/products/text_hub/service.py):
 *
 *   POST /api/text_hub/chat        {message, persona} -> {reply, persona}
 *   POST /api/text_hub/translate   {text, source_lang, target_lang, register}
 *                                   -> {translated_text, source_lang, target_lang}
 *   POST /api/text_hub/novel       {premise, genre, target_chapters,
 *                                    words_per_chapter, style_notes} -> {draft}
 *   POST /api/text_hub/essay       {topic, essay_type, target_words, tone,
 *                                    extra_instructions} -> {essay}
 *
 * Every route above is a STUB today -- it validates input and echoes a
 * canned response with no model call, so opening this page (and even
 * submitting a form) loads no models (01_PROJECT_DESIGN.md "When models
 * load and unload" -- the lazy-load rule). Clicking a card only toggles
 * which `.hub-view` is visible; nothing is fetched until a form is
 * submitted.
 *
 * Real logic replaces each stub in a later Phase-1 task -- Chatbot
 * (session + personas + SSE streaming) in Task 1.2, Translation in
 * Task 1.4, Essay Writer in Task 1.5, Novel Writer in Task 1.6 -- on top
 * of this file's view-switching and request plumbing.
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
    /** POST /api/text_hub/chat -> {reply, persona}. */
    chat(payload) {
      return postJSON("/api/text_hub/chat", payload);
    },
    /** POST /api/text_hub/translate -> {translated_text, source_lang, target_lang}. */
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
  // Chatbot view -- a plain request/response bubble per message for now;
  // streaming, personas, and session memory arrive in Task 1.2.
  // -------------------------------------------------------------------------

  function addBubble(log, role, text) {
    const bubble = document.createElement("div");
    bubble.className = `bubble bubble-${role}`;
    bubble.textContent = text || "";
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  function wireChat() {
    const log = document.getElementById("chat-log");
    const form = document.getElementById("chat-form");
    const input = document.getElementById("chat-input");
    const send = document.getElementById("chat-send");
    if (!log || !form || !input || !send) {
      return;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = input.value.trim();
      if (!message || send.disabled) {
        return;
      }
      addBubble(log, "user", message);
      input.value = "";
      send.disabled = true;
      try {
        const result = await textHubApi.chat({ message: message, persona: null });
        addBubble(log, "assistant", result.reply);
      } catch (err) {
        console.error("text_hub: chat failed", err);
        const bubble = addBubble(log, "assistant", `[error] ${err.message}`);
        bubble.classList.add("bubble-error");
      } finally {
        send.disabled = false;
        input.focus();
      }
    });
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
      } catch (err) {
        console.error("text_hub: translate failed", err);
        showError("translate", err.message);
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
