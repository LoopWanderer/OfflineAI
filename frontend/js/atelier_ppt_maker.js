/*
 * atelier_ppt_maker.js -- the PPT Maker sub-module view (Task 6.3).
 *
 * Drives the #view-ppt_maker section of frontend/pages/atelier.html against
 * backend/products/atelier/ppt_maker/service.py:
 *
 *   GET  /api/atelier/ppt_maker/config          tones/themes/bounds/pdf-availability
 *   GET  /api/atelier/ppt_maker/decks           session deck list
 *   POST /api/atelier/ppt_maker/outline         author outline -> job id
 *   GET  /api/atelier/ppt_maker/deck/{id}        full deck
 *   PUT  /api/atelier/ppt_maker/deck/{id}        persist edited outline
 *   DELETE .../deck/{id}                         drop a deck
 *   GET  .../deck/{id}/export                    download outline JSON
 *   POST /api/atelier/ppt_maker/import           import outline JSON
 *   POST /api/atelier/ppt_maker/images           batch Flux slide images -> job id
 *   POST /api/atelier/ppt_maker/render           python-pptx (+PDF) -> job id
 *   GET  /api/atelier/ppt_maker/job/{id}         poll outline/images/render jobs
 *
 * The flow (§7.2): form -> editable outline -> render -> download .pptx/.pdf.
 * Each Atelier sub-module is its OWN product-scope; switching away wipes this
 * one's session server-side, so this view reloads its (empty) deck list on the
 * "atelier:switch" event. Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/ppt_maker";
  const POLL_INTERVAL_MS = 500;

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
  function putJSON(path, body) {
    return requestJSON(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  const api = {
    config: () => requestJSON(`${BASE}/config`),
    decks: () => requestJSON(`${BASE}/decks`),
    deck: (id) => requestJSON(`${BASE}/deck/${encodeURIComponent(id)}`),
    updateDeck: (id, deck) => putJSON(`${BASE}/deck/${encodeURIComponent(id)}`, { deck }),
    deleteDeck: (id) =>
      requestJSON(`${BASE}/deck/${encodeURIComponent(id)}`, { method: "DELETE" }),
    exportDeck: (id) => requestJSON(`${BASE}/deck/${encodeURIComponent(id)}/export`),
    outline: (body) => postJSON(`${BASE}/outline`, body),
    importDeck: (deck) => postJSON(`${BASE}/import`, { deck }),
    images: (body) => postJSON(`${BASE}/images`, body),
    render: (body) => postJSON(`${BASE}/render`, body),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null; // {tones, themes, bounds, pdf_available, ...}
  let openDeck = null; // the full deck dict currently open in the editor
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
  function showError(id, message) {
    const node = $(id);
    if (!node) return;
    node.textContent = message || "";
    node.hidden = !message;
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
  // Home view: outline form + deck library
  // =======================================================================

  async function loadConfig() {
    if (cfg) return cfg;
    cfg = await api.config();
    const toneSel = $("ppt-tone");
    if (toneSel && !toneSel.options.length) {
      cfg.tones.forEach((t) => {
        const opt = el("option", null, t);
        opt.value = t;
        toneSel.appendChild(opt);
      });
      toneSel.value = cfg.default_tone;
    }
    const themeSel = $("ppt-theme");
    if (themeSel && !themeSel.options.length) {
      cfg.themes.forEach((t) => {
        const opt = el("option", null, `${t.name} — ${t.description}`);
        opt.value = t.id;
        themeSel.appendChild(opt);
      });
      themeSel.value = cfg.default_theme;
    }
    const count = $("ppt-slide-count");
    if (count) {
      count.min = String(cfg.min_slides);
      count.max = String(cfg.max_slides);
      if (!count.value) count.value = String(cfg.default_slides);
    }
    // PDF toggle honesty: gray it out + explain when LibreOffice is absent.
    const pdfToggle = $("ppt-include-pdf");
    const pdfHint = $("ppt-pdf-hint");
    if (pdfToggle && !cfg.pdf_available) {
      pdfToggle.disabled = true;
      pdfToggle.checked = false;
      if (pdfHint) pdfHint.textContent = "(LibreOffice not detected — .pptx only)";
    } else if (pdfHint) {
      pdfHint.textContent = "";
    }
    return cfg;
  }

  async function refreshDecks() {
    let data;
    try {
      data = await api.decks();
    } catch (err) {
      return; // sub-module not open yet / wiped
    }
    const list = $("ppt-deck-list");
    const empty = $("ppt-decks-empty");
    if (!list) return;
    list.innerHTML = "";
    const decks = data.decks || [];
    if (empty) empty.hidden = decks.length > 0;
    decks.forEach((d) => list.appendChild(deckRow(d)));
  }

  function deckRow(summary) {
    const li = el("li", "lt-course-row");
    const info = el("div", "lt-course-info");
    info.appendChild(el("strong", null, summary.title || "Untitled deck"));
    const bits = [`${summary.slide_count} slide(s)`];
    if (summary.tone) bits.push(summary.tone);
    if (summary.image_slots) bits.push(`${summary.image_slots} image slot(s)`);
    info.appendChild(el("span", "lt-course-meta", bits.join(" · ")));
    const actions = el("div", "lt-course-actions");
    const openBtn = el("button", "hub-primary", "Open");
    openBtn.type = "button";
    openBtn.addEventListener("click", () => openDeckById(summary.id));
    const exportBtn = el("button", "hub-secondary", "Export");
    exportBtn.type = "button";
    exportBtn.addEventListener("click", () => exportDeck(summary.id));
    const delBtn = el("button", "hub-secondary", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => {
      api.deleteDeck(summary.id).then(refreshDecks).catch(() => {});
    });
    actions.appendChild(openBtn);
    actions.appendChild(exportBtn);
    actions.appendChild(delBtn);
    li.appendChild(info);
    li.appendChild(actions);
    return li;
  }

  async function exportDeck(id) {
    try {
      const out = await api.exportDeck(id);
      triggerDownload(out.data_url, out.filename);
    } catch (err) {
      showError("ppt-outline-error", "Export failed: " + err.message);
    }
  }

  function triggerDownload(dataUrl, filename) {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function wireOutlineForm() {
    const form = $("ppt-outline-form");
    if (!form) return;
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      showError("ppt-outline-error", null);
      const topic = $("ppt-topic").value.trim();
      if (!topic) {
        showError("ppt-outline-error", "Please enter a topic for the deck.");
        return;
      }
      const body = {
        topic,
        audience: $("ppt-audience").value.trim() || "a general audience",
        slide_count: parseInt($("ppt-slide-count").value, 10) || cfg.default_slides,
        tone: $("ppt-tone").value,
        source_notes: $("ppt-source-notes").value.trim(),
      };
      const btn = $("ppt-outline-btn");
      btn.disabled = true;
      api
        .outline(body)
        .then((job) => {
          pollJob(
            job.id,
            { fillId: "ppt-outline-fill", phaseId: "ppt-outline-phase", progressId: "ppt-outline-progress" },
            (done) => {
              btn.disabled = false;
              refreshDecks();
              const deck = done.result && done.result.deck;
              if (deck) openDeck_(deck);
            },
            (message) => {
              btn.disabled = false;
              showError("ppt-outline-error", "Outline failed: " + message);
            }
          );
        })
        .catch((err) => {
          btn.disabled = false;
          showError("ppt-outline-error", "Outline failed: " + err.message);
        });
    });
  }

  function wireImport() {
    const input = $("ppt-import-input");
    if (!input) return;
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        let deck;
        try {
          deck = JSON.parse(reader.result);
        } catch (err) {
          showError("ppt-outline-error", "That file is not valid JSON.");
          return;
        }
        api
          .importDeck(deck)
          .then(() => {
            refreshDecks();
            showError("ppt-outline-error", null);
          })
          .catch((err) => showError("ppt-outline-error", "Import failed: " + err.message));
      };
      reader.readAsText(file);
      input.value = "";
    });
  }

  // =======================================================================
  // Editor view: the editable outline + render controls
  // =======================================================================

  async function openDeckById(id) {
    try {
      const deck = await api.deck(id);
      openDeck_(deck);
    } catch (err) {
      showError("ppt-outline-error", "Could not open deck: " + err.message);
    }
  }

  function openDeck_(deck) {
    openDeck = deck;
    $("ppt-home").hidden = true;
    $("ppt-editor-view").hidden = false;
    showError("ppt-editor-error", null);
    showError("ppt-render-error", null);
    $("ppt-downloads").hidden = true;
    const note = $("ppt-render-note");
    if (note) note.hidden = true;
    $("ppt-deck-title").textContent = deck.title || "Deck";
    const metaBits = [];
    if (deck.audience) metaBits.push(`for ${deck.audience}`);
    if (deck.tone) metaBits.push(deck.tone);
    metaBits.push(`${(deck.slides || []).length} slides`);
    $("ppt-deck-meta").textContent = metaBits.join(" · ");
    if (cfg && $("ppt-theme")) $("ppt-theme").value = deck.theme || cfg.default_theme;
    renderEditor(deck);
    updateImageSlotCount(deck);
  }

  function updateImageSlotCount(deck) {
    const slots = (deck.slides || []).filter((s) => (s.image_prompt || "").trim()).length;
    const label = $("ppt-image-slot-count");
    if (label) label.textContent = slots ? `(${slots} slide(s) with a prompt)` : "(no image prompts)";
    const toggle = $("ppt-include-images");
    if (toggle && !slots) {
      toggle.checked = false;
      toggle.disabled = true;
    } else if (toggle) {
      toggle.disabled = false;
    }
  }

  // Build one editable card per slide. Editing writes straight back into the
  // in-memory openDeck; "Save edits" PUTs it (server re-validates).
  function renderEditor(deck) {
    const host = $("ppt-outline-editor");
    if (!host) return;
    host.innerHTML = "";
    (deck.slides || []).forEach((slide, index) => {
      host.appendChild(slideCard(slide, index));
    });
  }

  function slideCard(slide, index) {
    const card = el("div", "ppt-slide-card");
    const head = el("div", "ppt-slide-head");
    head.appendChild(el("span", "ppt-slide-num", `${index + 1}`));
    head.appendChild(el("span", "ppt-slide-type", slide.type));
    card.appendChild(head);

    card.appendChild(fieldInput("Title", slide.title || "", (v) => (slide.title = v)));

    if (slide.type === "title" || slide.type === "closing") {
      card.appendChild(
        fieldInput("Subtitle", slide.subtitle || "", (v) => (slide.subtitle = v))
      );
    }
    if (Array.isArray(slide.bullets)) {
      card.appendChild(
        fieldTextarea("Bullets (one per line)", slide.bullets.join("\n"), (v) => {
          slide.bullets = v.split("\n").map((s) => s.trim()).filter(Boolean);
        })
      );
    }
    if (slide.type === "content") {
      card.appendChild(
        fieldTextarea("Speaker notes", slide.speaker_notes || "", (v) => (slide.speaker_notes = v))
      );
      card.appendChild(
        fieldInput("Image prompt (optional)", slide.image_prompt || "", (v) => {
          const t = v.trim();
          if (t) slide.image_prompt = t;
          else delete slide.image_prompt;
          updateImageSlotCount(openDeck);
        })
      );
    }
    return card;
  }

  function fieldInput(label, value, onChange) {
    const wrap = el("label", "ppt-field");
    wrap.appendChild(el("span", "ppt-field-label", label));
    const input = el("input", "ppt-field-input");
    input.type = "text";
    input.value = value;
    input.addEventListener("input", () => onChange(input.value));
    wrap.appendChild(input);
    return wrap;
  }

  function fieldTextarea(label, value, onChange) {
    const wrap = el("label", "ppt-field");
    wrap.appendChild(el("span", "ppt-field-label", label));
    const ta = el("textarea", "ppt-field-input");
    ta.rows = Math.min(6, Math.max(2, value.split("\n").length));
    ta.value = value;
    ta.addEventListener("input", () => onChange(ta.value));
    wrap.appendChild(ta);
    return wrap;
  }

  function wireEditorActions() {
    const back = $("ppt-editor-back");
    if (back) back.addEventListener("click", (e) => (e.preventDefault(), backToDecks()));

    const save = $("ppt-save-btn");
    if (save)
      save.addEventListener("click", () => {
        if (!openDeck) return;
        showError("ppt-editor-error", null);
        save.disabled = true;
        api
          .updateDeck(openDeck.id, openDeck)
          .then((res) => {
            save.disabled = false;
            openDeck = res.deck;
            $("ppt-deck-title").textContent = openDeck.title || "Deck";
            updateImageSlotCount(openDeck);
            flash(save, "Saved");
          })
          .catch((err) => {
            save.disabled = false;
            showError("ppt-editor-error", "Save failed: " + err.message);
          });
      });

    const exportBtn = $("ppt-deck-export");
    if (exportBtn)
      exportBtn.addEventListener("click", () => {
        if (openDeck) exportDeck(openDeck.id);
      });

    const renderBtn = $("ppt-render-btn");
    if (renderBtn) renderBtn.addEventListener("click", runRender);
  }

  function flash(btn, text) {
    const original = btn.textContent;
    btn.textContent = text;
    setTimeout(() => (btn.textContent = original), 1200);
  }

  // Render = optionally save edits, optionally generate images, then render.
  function runRender() {
    if (!openDeck) return;
    showError("ppt-render-error", null);
    const note = $("ppt-render-note");
    if (note) note.hidden = true;
    $("ppt-downloads").hidden = true;
    const renderBtn = $("ppt-render-btn");
    renderBtn.disabled = true;

    const includeImages = $("ppt-include-images").checked;
    const includePdf = $("ppt-include-pdf").checked;
    const theme = $("ppt-theme").value;

    // Persist edits first so the render uses the latest outline.
    api
      .updateDeck(openDeck.id, openDeck)
      .then((res) => {
        openDeck = res.deck;
        if (includeImages) return generateImagesThenRender(theme, includePdf);
        return doRender(theme, includeImages, includePdf);
      })
      .catch((err) => {
        renderBtn.disabled = false;
        showError("ppt-render-error", "Render failed: " + err.message);
      });
  }

  function generateImagesThenRender(theme, includePdf) {
    return api.images({ deck_id: openDeck.id }).then((job) => {
      return new Promise((resolve, reject) => {
        pollJob(
          job.id,
          { fillId: "ppt-render-fill", phaseId: "ppt-render-phase", progressId: "ppt-render-progress" },
          () => resolve(doRender(theme, true, includePdf)),
          (message) => reject(new Error(message))
        );
      });
    });
  }

  function doRender(theme, includeImages, includePdf) {
    return api
      .render({ deck_id: openDeck.id, theme, include_images: includeImages, include_pdf: includePdf })
      .then((job) => {
        pollJob(
          job.id,
          { fillId: "ppt-render-fill", phaseId: "ppt-render-phase", progressId: "ppt-render-progress" },
          (done) => {
            $("ppt-render-btn").disabled = false;
            showRenderResult(done.result);
          },
          (message) => {
            $("ppt-render-btn").disabled = false;
            showError("ppt-render-error", "Render failed: " + message);
          }
        );
      });
  }

  function showRenderResult(result) {
    if (!result || !result.pptx) return;
    const downloads = $("ppt-downloads");
    const pptxLink = $("ppt-download-pptx");
    pptxLink.href = result.pptx.data_url;
    pptxLink.download = result.pptx.filename;
    const pdfLink = $("ppt-download-pdf");
    if (result.pdf) {
      pdfLink.href = result.pdf.data_url;
      pdfLink.download = result.pdf.filename;
      pdfLink.hidden = false;
    } else {
      pdfLink.hidden = true;
    }
    downloads.hidden = false;
    // The honest pptx-only note when PDF was requested but unavailable.
    const note = $("ppt-render-note");
    if (note) {
      if (result.pdf_note) {
        note.textContent = result.pdf_note;
        note.hidden = false;
      } else {
        note.hidden = true;
      }
    }
  }

  function backToDecks() {
    $("ppt-editor-view").hidden = true;
    $("ppt-home").hidden = false;
    openDeck = null;
    refreshDecks();
  }

  // =======================================================================
  // init
  // =======================================================================

  function init() {
    if (initialized) return;
    if (!$("ppt-outline-form")) return; // not on the Atelier page
    initialized = true;
    loadConfig().catch(() => {});
    wireOutlineForm();
    wireImport();
    wireEditorActions();
  }

  document.addEventListener("atelier:switch", (event) => {
    const detail = (event && event.detail) || {};
    if (detail.module === "ppt_maker") {
      init();
      loadConfig().then(refreshDecks).catch(() => {});
    } else if (detail.previous === "ppt_maker") {
      // Left PPT Maker -> the server wiped its session; drop local state.
      openDeck = null;
      const ev = $("ppt-editor-view");
      const home = $("ppt-home");
      if (ev) ev.hidden = true;
      if (home) home.hidden = false;
    }
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.pptMakerApi = api;
})(window);
