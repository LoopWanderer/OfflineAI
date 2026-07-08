/*
 * atelier_storyforge_studio.js -- the Storyforge Studio sub-module view (Task 6.4).
 *
 * Drives the #view-storyforge_studio section of frontend/pages/atelier.html
 * against backend/products/atelier/storyforge_studio/service.py:
 *
 *   GET  /api/atelier/storyforge_studio/config            form data + capabilities
 *   GET  /api/atelier/storyforge_studio/stories           session story list
 *   POST /api/atelier/storyforge_studio/story             author a story -> job
 *   GET  /api/atelier/storyforge_studio/story/{id}         full story + images + narration
 *   PUT  .../story/{id}                                    persist edited story
 *   DELETE .../story/{id}                                  drop a story
 *   GET  .../story/{id}/export                             download story JSON
 *   POST .../import                                        import story JSON
 *   GET  .../character_loras   POST .../character_lora      list / upload character LoRAs
 *   POST .../illustrate                                    per-page Flux batch / regenerate -> job
 *   POST .../story/{id}/reference                          accept a page as the character reference
 *   POST .../narrate   POST .../pdf   POST .../video        narration / PDF / clip -> job
 *   GET  .../job/{id}                                      poll every job kind
 *
 * The flow (§7.2): story form -> page-by-page review (text edit + image
 * regenerate) -> export PDF + narration (+ optional clip). Each Atelier
 * sub-module is its OWN product-scope; switching away wipes this one's session
 * server-side, so this view reloads on the "atelier:switch" event. Plain JS, no
 * framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/storyforge_studio";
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
    stories: () => requestJSON(`${BASE}/stories`),
    story: (id) => requestJSON(`${BASE}/story/${encodeURIComponent(id)}`),
    author: (body) => postJSON(`${BASE}/story`, body),
    updateStory: (id, story) => putJSON(`${BASE}/story/${encodeURIComponent(id)}`, { story }),
    deleteStory: (id) =>
      requestJSON(`${BASE}/story/${encodeURIComponent(id)}`, { method: "DELETE" }),
    exportStory: (id) => requestJSON(`${BASE}/story/${encodeURIComponent(id)}/export`),
    importStory: (story) => postJSON(`${BASE}/import`, { story }),
    charLoras: () => requestJSON(`${BASE}/character_loras`),
    illustrate: (body) => postJSON(`${BASE}/illustrate`, body),
    reference: (id, pageIndex) =>
      postJSON(`${BASE}/story/${encodeURIComponent(id)}/reference`, { page_index: pageIndex }),
    narrate: (body) => postJSON(`${BASE}/narrate`, body),
    pdf: (body) => postJSON(`${BASE}/pdf`, body),
    video: (body) => postJSON(`${BASE}/video`, body),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null;
  let openStory = null; // {story, images, reference, narration}
  let initialized = false;

  // ---- tiny DOM helpers --------------------------------------------------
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
  function option(value, label) {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = label;
    return o;
  }
  function triggerDownload(dataUrl, filename) {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // ---- job polling (mirrors the PPT Maker view) --------------------------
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
  // Config + home (form + story library)
  // =======================================================================

  async function loadConfig() {
    if (cfg) return cfg;
    cfg = await api.config();
    fillSelect("sf-format", cfg.formats.map((f) => [f.id, f.name]), cfg.default_format);
    fillSelect("sf-mood", cfg.moods.map((m) => [m, m]), cfg.default_mood);
    fillSelect("sf-style", cfg.styles.map((s) => [s.id, s.name]), cfg.default_style);
    fillSelect(
      "sf-narrate-lang",
      cfg.narration_languages.map((l) => [l.code, l.name]),
      cfg.default_narration_language
    );
    if (cfg.higgs_enabled && cfg.higgs_note) {
      const note = $("sf-higgs-note");
      if (note) {
        note.textContent = cfg.higgs_note;
        note.hidden = false;
      }
    }
    return cfg;
  }

  function fillSelect(id, pairs, selected) {
    const sel = $(id);
    if (!sel || sel.options.length) return;
    pairs.forEach(([value, label]) => sel.appendChild(option(value, label)));
    if (selected != null) sel.value = selected;
  }

  async function refreshStories() {
    let stories = [];
    try {
      stories = (await api.stories()).stories || [];
    } catch (err) {
      /* leave empty */
    }
    const list = $("sf-story-list");
    const empty = $("sf-stories-empty");
    if (!list) return;
    list.innerHTML = "";
    if (empty) empty.hidden = stories.length > 0;
    stories.forEach((s) => list.appendChild(storyListItem(s)));
  }

  function storyListItem(summary) {
    const li = el("li", "lt-course-card");
    const meta = `${summary.page_count} pages · ${summary.format} · ${summary.mood}`;
    li.appendChild(el("h4", null, summary.title || "(untitled)"));
    li.appendChild(el("p", "studio-note", meta));
    const actions = el("div", "lt-form-actions");
    const openBtn = el("button", "hub-primary", "Open");
    openBtn.type = "button";
    openBtn.addEventListener("click", () => openStoryById(summary.id));
    const exportBtn = el("button", "hub-secondary", "Export");
    exportBtn.type = "button";
    exportBtn.addEventListener("click", () => exportStory(summary.id));
    const delBtn = el("button", "hub-secondary", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => {
      api.deleteStory(summary.id).then(refreshStories).catch(() => {});
    });
    actions.append(openBtn, exportBtn, delBtn);
    li.appendChild(actions);
    return li;
  }

  async function exportStory(id) {
    try {
      const out = await api.exportStory(id);
      triggerDownload(out.data_url, out.filename);
    } catch (err) {
      showError("sf-author-error", "Export failed: " + err.message);
    }
  }

  function wireStoryForm() {
    const form = $("sf-story-form");
    if (!form || form.dataset.wired) return;
    form.dataset.wired = "1";
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      showError("sf-author-error", "");
      const body = {
        premise: $("sf-premise").value.trim(),
        format: $("sf-format").value,
        mood: $("sf-mood").value,
        audience_age: parseInt($("sf-age").value, 10) || cfg.default_age,
        page_count: parseInt($("sf-pages-count").value, 10) || cfg.default_pages,
      };
      if (!body.premise) {
        showError("sf-author-error", "Please enter a premise.");
        return;
      }
      $("sf-author-btn").disabled = true;
      api
        .author(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "sf-author-progress", fillId: "sf-author-fill", phaseId: "sf-author-phase" },
            (done) => {
              $("sf-author-btn").disabled = false;
              refreshStories();
              openStoryById(done.result.story.id);
            },
            (err) => {
              $("sf-author-btn").disabled = false;
              showError("sf-author-error", err);
            }
          )
        )
        .catch((err) => {
          $("sf-author-btn").disabled = false;
          showError("sf-author-error", err.message);
        });
    });

    const importInput = $("sf-import-input");
    if (importInput) {
      importInput.addEventListener("change", () => {
        const file = importInput.files && importInput.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          let parsed;
          try {
            parsed = JSON.parse(reader.result);
          } catch (err) {
            showError("sf-author-error", "That file is not valid JSON.");
            return;
          }
          api
            .importStory(parsed)
            .then((res) => {
              refreshStories();
              openStoryById(res.summary.id);
            })
            .catch((err) => showError("sf-author-error", "Import failed: " + err.message));
        };
        reader.readAsText(file);
        importInput.value = "";
      });
    }
  }

  // =======================================================================
  // Book view (page-by-page review + export)
  // =======================================================================

  function showBookView(show) {
    const home = $("sf-home");
    const book = $("sf-book-view");
    if (home) home.hidden = show;
    if (book) book.hidden = !show;
  }

  async function openStoryById(id) {
    showError("sf-book-error", "");
    try {
      openStory = await api.story(id);
    } catch (err) {
      showError("sf-author-error", "Could not open story: " + err.message);
      return;
    }
    const story = openStory.story;
    $("sf-book-title").textContent = story.title || "Story";
    const chars = (story.characters || []).map((c) => c.name).join(", ");
    $("sf-book-meta").textContent =
      `${story.pages.length} pages · ${story.format} · ${story.mood} · age ${story.audience_age}` +
      (chars ? ` · characters: ${chars}` : "");
    refreshCharLoras();
    renderPages();
    // Reflect any prior narration.
    const nr = openStory.narration;
    if (nr) {
      const note = $("sf-higgs-note");
      if (note && nr.higgs_used) note.hidden = false;
    }
    showBookView(true);
  }

  function imagesByIndex() {
    const map = {};
    (openStory.images || []).forEach((im) => (map[im.page_index] = im));
    return map;
  }

  function referenceIndex() {
    return openStory.reference ? openStory.reference.page_index : null;
  }

  function renderPages() {
    const container = $("sf-pages");
    if (!container) return;
    container.innerHTML = "";
    const imgs = imagesByIndex();
    const refIdx = referenceIndex();
    (openStory.story.pages || []).forEach((page) => {
      container.appendChild(pageCard(page, imgs[page.index], refIdx));
    });
  }

  function pageCard(page, image, refIdx) {
    const card = el("div", "sf-page-card");
    card.appendChild(el("h4", null, `Page ${page.index + 1}`));

    // Illustration (or a placeholder).
    const figure = el("div", "sf-page-figure");
    if (image && image.data_url) {
      const img = document.createElement("img");
      img.src = image.data_url;
      img.alt = `Illustration for page ${page.index + 1}`;
      img.loading = "lazy";
      figure.appendChild(img);
      const badge = el(
        "span",
        "sf-base-badge",
        image.base === "q5ks" ? "Q5_K_S + IP-Adapter" : "fp8"
      );
      figure.appendChild(badge);
      if (refIdx === page.index) figure.appendChild(el("span", "sf-ref-badge", "★ reference"));
    } else {
      figure.appendChild(el("div", "sf-page-placeholder", "not illustrated yet"));
    }
    card.appendChild(figure);

    // Editable page text.
    const ta = document.createElement("textarea");
    ta.className = "sf-page-text";
    ta.rows = 3;
    ta.value = page.text || "";
    ta.dataset.pageIndex = String(page.index);
    card.appendChild(ta);

    // Per-page actions.
    const actions = el("div", "lt-form-actions");
    const regen = el("button", "hub-secondary", image ? "Regenerate" : "Illustrate");
    regen.type = "button";
    regen.addEventListener("click", () => regeneratePage(page.index, regen));
    actions.appendChild(regen);

    if (image) {
      const accept = el("button", "hub-secondary", refIdx === page.index ? "Reference ★" : "Use as reference");
      accept.type = "button";
      accept.disabled = refIdx === page.index;
      accept.addEventListener("click", () => acceptReference(page.index));
      actions.appendChild(accept);

      if (cfg && cfg.video && cfg.video.available) {
        const animate = el("button", "hub-secondary", "Animate");
        animate.type = "button";
        animate.addEventListener("click", () => animatePage(page.index, animate));
        actions.appendChild(animate);
      }
    }
    card.appendChild(actions);

    // A slot for a per-page animated clip.
    card.appendChild(el("div", "sf-page-clip"));
    return card;
  }

  function gatherEditedStory() {
    const story = JSON.parse(JSON.stringify(openStory.story));
    document.querySelectorAll("#sf-pages .sf-page-text").forEach((ta) => {
      const idx = parseInt(ta.dataset.pageIndex, 10);
      const page = story.pages.find((p) => p.index === idx);
      if (page) page.text = ta.value;
    });
    return story;
  }

  function wireBookActions() {
    if ($("sf-book-view").dataset.wired) return;
    $("sf-book-view").dataset.wired = "1";

    $("sf-book-back").addEventListener("click", (e) => {
      e.preventDefault();
      openStory = null;
      showBookView(false);
      refreshStories();
    });

    $("sf-illustrate-btn").addEventListener("click", () => illustrateAll());
    $("sf-save-btn").addEventListener("click", () => saveEdits());
    $("sf-export-btn").addEventListener("click", () => exportStory(openStory.story.id));
    $("sf-narrate-btn").addEventListener("click", () => narrate());
    $("sf-pdf-btn").addEventListener("click", () => buildPdf());

    const loraInput = $("sf-lora-input");
    if (loraInput) {
      loraInput.addEventListener("change", () => uploadCharLora(loraInput));
    }
  }

  function saveEdits() {
    showError("sf-book-error", "");
    api
      .updateStory(openStory.story.id, gatherEditedStory())
      .then((res) => {
        openStory.story = res.story;
        renderPages();
      })
      .catch((err) => showError("sf-book-error", "Save failed: " + err.message));
  }

  function illustrateAll() {
    showError("sf-book-error", "");
    $("sf-illustrate-btn").disabled = true;
    api
      .illustrate({ story_id: openStory.story.id, style: $("sf-style").value, character_lora_id: $("sf-char-lora").value || null })
      .then((job) =>
        pollJob(
          job.id,
          { progressId: "sf-illustrate-progress", fillId: "sf-illustrate-fill", phaseId: "sf-illustrate-phase" },
          () => {
            $("sf-illustrate-btn").disabled = false;
            openStoryById(openStory.story.id);
          },
          (err) => {
            $("sf-illustrate-btn").disabled = false;
            showError("sf-book-error", err);
          }
        )
      )
      .catch((err) => {
        $("sf-illustrate-btn").disabled = false;
        showError("sf-book-error", err.message);
      });
  }

  function regeneratePage(pageIndex, btn) {
    showError("sf-book-error", "");
    btn.disabled = true;
    const bump = Math.floor(Math.random() * 1e6) + 1; // a fresh take for a "miss"
    api
      .illustrate({
        story_id: openStory.story.id,
        style: $("sf-style").value,
        character_lora_id: $("sf-char-lora").value || null,
        page_indices: [pageIndex],
        variation: bump,
      })
      .then((job) =>
        pollJob(
          job.id,
          { progressId: "sf-illustrate-progress", fillId: "sf-illustrate-fill", phaseId: "sf-illustrate-phase" },
          () => openStoryById(openStory.story.id),
          (err) => {
            btn.disabled = false;
            showError("sf-book-error", err);
          }
        )
      )
      .catch((err) => {
        btn.disabled = false;
        showError("sf-book-error", err.message);
      });
  }

  function acceptReference(pageIndex) {
    api
      .reference(openStory.story.id, pageIndex)
      .then((res) => {
        openStory.reference = res.reference;
        renderPages();
      })
      .catch((err) => showError("sf-book-error", "Could not accept reference: " + err.message));
  }

  function animatePage(pageIndex, btn) {
    showError("sf-book-error", "");
    btn.disabled = true;
    const prevLabel = btn.textContent;
    btn.textContent = "Animating…";
    api
      .video({ story_id: openStory.story.id, page_index: pageIndex })
      .then((job) =>
        pollJob(
          job.id,
          {},
          (done) => {
            btn.disabled = false;
            btn.textContent = prevLabel;
            const clip = done.result.clip;
            const card = btn.closest(".sf-page-card");
            const slot = card && card.querySelector(".sf-page-clip");
            if (slot) {
              slot.innerHTML = "";
              if (clip.mime.startsWith("video/")) {
                const v = document.createElement("video");
                v.src = clip.data_url;
                v.controls = true;
                slot.appendChild(v);
              } else {
                const im = document.createElement("img");
                im.src = clip.data_url;
                im.alt = "Animated clip";
                slot.appendChild(im);
              }
            }
          },
          (err) => {
            btn.disabled = false;
            btn.textContent = prevLabel;
            showError("sf-book-error", err);
          }
        )
      )
      .catch((err) => {
        btn.disabled = false;
        btn.textContent = prevLabel;
        showError("sf-book-error", err.message);
      });
  }

  // ---- character LoRAs ---------------------------------------------------

  async function refreshCharLoras() {
    const sel = $("sf-char-lora");
    if (!sel) return;
    let loras = [];
    try {
      loras = (await api.charLoras()).loras || [];
    } catch (err) {
      /* leave "None" only */
    }
    const current = sel.value;
    sel.innerHTML = "";
    sel.appendChild(option("", "None"));
    loras.forEach((l) => sel.appendChild(option(l.id, l.label || l.id)));
    if (current) sel.value = current;
  }

  function uploadCharLora(input) {
    const file = input.files && input.files[0];
    if (!file) return;
    showError("sf-book-error", "");
    const form = new FormData();
    form.append("file", file);
    form.append("label", file.name.replace(/\.safetensors$/i, ""));
    fetch(`${BASE}/character_lora`, { method: "POST", body: form })
      .then((r) => (r.ok ? r.json() : r.json().then((b) => Promise.reject(new Error(b.detail || r.statusText)))))
      .then((res) => {
        refreshCharLoras().then(() => {
          const sel = $("sf-char-lora");
          if (sel && res.lora) sel.value = res.lora.id;
        });
      })
      .catch((err) => showError("sf-book-error", "LoRA upload failed: " + err.message));
    input.value = "";
  }

  // ---- narration + PDF ---------------------------------------------------

  function narrate() {
    showError("sf-narrate-error", "");
    $("sf-narrate-btn").disabled = true;
    api
      .narrate({ story_id: openStory.story.id, language: $("sf-narrate-lang").value })
      .then((job) =>
        pollJob(
          job.id,
          { progressId: "sf-narrate-progress", fillId: "sf-narrate-fill", phaseId: "sf-narrate-phase" },
          (done) => {
            $("sf-narrate-btn").disabled = false;
            const result = done.result;
            $("sf-narrate-result").hidden = false;
            $("sf-book-audio").src = result.book.wav.data_url;
            const wav = $("sf-download-wav");
            wav.href = result.book.wav.data_url;
            wav.download = result.book.wav.filename;
            const mp3 = $("sf-download-mp3");
            if (result.book.mp3) {
              mp3.href = result.book.mp3.data_url;
              mp3.download = result.book.mp3.filename;
              mp3.hidden = false;
            } else {
              mp3.hidden = true;
            }
            const note = $("sf-mp3-note");
            if (note) {
              note.textContent = result.mp3_note || "";
              note.hidden = !result.mp3_note;
            }
          },
          (err) => {
            $("sf-narrate-btn").disabled = false;
            showError("sf-narrate-error", err);
          }
        )
      )
      .catch((err) => {
        $("sf-narrate-btn").disabled = false;
        showError("sf-narrate-error", err.message);
      });
  }

  function buildPdf() {
    showError("sf-pdf-error", "");
    $("sf-pdf-btn").disabled = true;
    api
      .pdf({ story_id: openStory.story.id })
      .then((job) =>
        pollJob(
          job.id,
          { progressId: "sf-pdf-progress", fillId: "sf-pdf-fill", phaseId: "sf-pdf-phase" },
          (done) => {
            $("sf-pdf-btn").disabled = false;
            const link = $("sf-download-pdf");
            link.href = done.result.pdf.data_url;
            link.download = done.result.pdf.filename;
            $("sf-pdf-downloads").hidden = false;
          },
          (err) => {
            $("sf-pdf-btn").disabled = false;
            showError("sf-pdf-error", err);
          }
        )
      )
      .catch((err) => {
        $("sf-pdf-btn").disabled = false;
        showError("sf-pdf-error", err.message);
      });
  }

  // =======================================================================
  // Lifecycle
  // =======================================================================

  function init() {
    if (initialized) return;
    if (!$("sf-story-form")) return; // not on the Atelier page
    initialized = true;
    loadConfig()
      .then(() => {
        wireStoryForm();
        wireBookActions();
      })
      .catch(() => {});
  }

  document.addEventListener("atelier:switch", (event) => {
    const detail = (event && event.detail) || {};
    if (detail.module === "storyforge_studio") {
      init();
      loadConfig()
        .then(() => {
          wireStoryForm();
          wireBookActions();
          showBookView(false);
          refreshStories();
        })
        .catch(() => {});
    } else if (detail.previous === "storyforge_studio") {
      // Left Storyforge -> the server wiped its session; drop local state.
      openStory = null;
      showBookView(false);
    }
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.storyforgeApi = api;
})(window);
