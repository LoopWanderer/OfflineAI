/*
 * atelier_clothes_designer.js -- Atelier -> Clothes Designer (2026-12-08).
 *
 * Drives #view-clothes_designer against backend/products/atelier/clothes_designer:
 *   GET  /config      pieces + options, cuts, occasions, styles, mask modes
 *   POST /analyze     the VLM reads the photo and suggests options (job)
 *   POST /design      Flux draws each piece, 1-3 variants (job)
 *   POST /tryon       the chosen variants go onto the photo (job)
 *
 * Flow: photo (+ optional suggestions) -> per-piece options -> designs (pick a
 * variant per piece, redesign any one) -> try-on with before/after. Plain JS,
 * no build, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/clothes_designer";
  const POLL_MS = 500;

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
      body: JSON.stringify(body),
    });
  }

  const api = {
    config: () => requestJSON(`${BASE}/config`),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
    analyze: (body) => postJSON(`${BASE}/analyze`, body),
    design: (body) => postJSON(`${BASE}/design`, body),
    tryon: (body) => postJSON(`${BASE}/tryon`, body),
  };

  let cfg = null;
  let initialized = false;
  let photoUrl = null;
  let analysis = null;
  let pieceValues = {}; // piece id -> {options, colour, details, include}
  let designs = {}; // piece id -> design result + chosen index
  let designOrder = [];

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
    node.textContent = message || "";
    node.hidden = !message;
  }
  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("could not read the file"));
      reader.readAsDataURL(file);
    });
  }
  function fillSelect(select, values, selected) {
    select.innerHTML = "";
    values.forEach((value) => {
      const option = el("option", null, value);
      option.value = value;
      if (value === selected) option.selected = true;
      select.appendChild(option);
    });
  }
  function pieceSpec(id) {
    return cfg.pieces.find((p) => p.id === id);
  }

  function pollJob(jobId, prefix, onDone, onError) {
    const progress = $(`${prefix}-progress`);
    const fill = $(`${prefix}-fill`);
    const phase = $(`${prefix}-phase`);
    progress.hidden = false;
    window.OfflineAI.showCancel(progress, jobId);
    function finish(fn) {
      progress.hidden = true;
      fn();
    }
    function tick() {
      api
        .job(jobId)
        .then((job) => {
          phase.textContent = job.phase || "Working…";
          fill.style.width = Math.round((job.progress || 0) * 100) + "%";
          if (job.status === "complete") finish(() => onDone(job));
          else if (job.status === "error") finish(() => onError(job.error || "the job failed"));
          else setTimeout(tick, POLL_MS);
        })
        .catch((err) => finish(() => onError(err.message)));
    }
    tick();
  }

  // ---- step 1: photo + suggestions ---------------------------------------
  function wirePhoto() {
    $("cd-photo").addEventListener("change", async () => {
      const file = $("cd-photo").files[0];
      if (!file) return;
      try {
        photoUrl = await fileToDataUrl(file);
      } catch (err) {
        showError("cd-analyze-error", err.message);
        return;
      }
      $("cd-photo-preview").src = photoUrl;
      $("cd-photo-preview").hidden = false;
      $("cd-analyze-btn").disabled = false;
      $("cd-analysis").hidden = true;
      $("cd-tryon-result").hidden = true;
      updateTryonPanel();
    });
    $("cd-analyze-btn").addEventListener("click", () => {
      if (!photoUrl) return;
      showError("cd-analyze-error", "");
      $("cd-analyze-btn").disabled = true;
      api
        .analyze({ photo: photoUrl })
        .then((job) =>
          pollJob(
            job.id,
            "cd-analyze",
            (done) => {
              $("cd-analyze-btn").disabled = false;
              showAnalysis(done.result.analysis);
            },
            (err) => {
              $("cd-analyze-btn").disabled = false;
              showError("cd-analyze-error", err);
            }
          )
        )
        .catch((err) => {
          $("cd-analyze-btn").disabled = false;
          showError("cd-analyze-error", err.message);
        });
    });
    $("cd-apply-btn").addEventListener("click", applySuggestions);
  }

  function showAnalysis(result) {
    analysis = result;
    let summary = result.summary || "";
    if (!result.full_body) {
      summary += " This photo may not show the whole body; the try-on works best with a head-to-feet photo.";
    }
    $("cd-analysis-summary").textContent = summary;
    $("cd-analysis-colours").textContent = result.colours.length
      ? `Colours that would suit: ${result.colours.join(", ")}`
      : "";
    const tips = $("cd-analysis-tips");
    tips.innerHTML = "";
    (result.tips || []).forEach((tip) => tips.appendChild(el("li", null, tip)));
    $("cd-analysis").hidden = false;
  }

  function applySuggestions() {
    if (!analysis) return;
    $("cd-outfit").value = analysis.outfit;
    $("cd-outerwear").checked = Boolean(analysis.suggestions.outerwear);
    if (analysis.occasion) $("cd-occasion").value = analysis.occasion;
    if (analysis.style) $("cd-style").value = analysis.style;
    const colourFor = { top: 0, dress: 0, bottom: 1, outerwear: 2 };
    Object.keys(analysis.suggestions).forEach((piece) => {
      const values = ensureValues(piece);
      Object.assign(values.options, analysis.suggestions[piece]);
      const colour = analysis.colours[colourFor[piece]];
      if (colour && !values.colour) values.colour = colour;
    });
    renderPieces();
  }

  // ---- step 2: per-piece options -----------------------------------------
  function ensureValues(piece) {
    if (!pieceValues[piece]) {
      pieceValues[piece] = {
        options: Object.assign({}, pieceSpec(piece).defaults),
        colour: "",
        details: "",
        include: true,
      };
    }
    return pieceValues[piece];
  }

  function activePieces() {
    const pieces = $("cd-outfit").value === "dress" ? ["dress"] : ["top", "bottom"];
    if ($("cd-outerwear").checked) pieces.push("outerwear");
    return pieces;
  }

  function labelFor(key) {
    return key.charAt(0).toUpperCase() + key.slice(1);
  }

  function renderPieces() {
    const box = $("cd-pieces");
    box.innerHTML = "";
    const separates = $("cd-outfit").value !== "dress";
    activePieces().forEach((piece) => {
      const spec = pieceSpec(piece);
      const values = ensureValues(piece);
      const fs = el("fieldset", "cd-piece");
      fs.id = `cd-piece-${piece}`;
      const legend = el("legend");
      if (separates && piece !== "outerwear") {
        const include = document.createElement("input");
        include.type = "checkbox";
        include.checked = values.include;
        include.addEventListener("change", () => (values.include = include.checked));
        legend.appendChild(include);
        legend.appendChild(document.createTextNode(" "));
      }
      legend.appendChild(document.createTextNode(spec.name));
      fs.appendChild(legend);
      Object.keys(spec.options).forEach((key) => {
        const label = el("label", null, labelFor(key));
        const select = document.createElement("select");
        select.dataset.option = key;
        fillSelect(select, spec.options[key], values.options[key]);
        select.addEventListener("change", () => (values.options[key] = select.value));
        label.appendChild(select);
        fs.appendChild(label);
      });
      [["colour", "e.g. sage green", 40], ["details", "e.g. pearl buttons, a slit at the side", 160]].forEach(
        ([field, placeholder, max]) => {
          const label = el("label", null, labelFor(field));
          const input = document.createElement("input");
          input.type = "text";
          input.maxLength = max;
          input.placeholder = placeholder;
          input.value = values[field];
          input.dataset.field = field;
          input.addEventListener("input", () => (values[field] = input.value));
          label.appendChild(input);
          fs.appendChild(label);
        }
      );
      box.appendChild(fs);
    });
  }

  function pieceInput(piece) {
    const values = ensureValues(piece);
    return { piece, options: values.options, colour: values.colour.trim(), details: values.details.trim() };
  }

  function outfitBase() {
    return {
      cut: $("cd-cut").value,
      occasion: $("cd-occasion").value,
      style: $("cd-style").value,
      variants: parseInt($("cd-variants").value, 10),
    };
  }

  function runDesign(pieces, onDone) {
    showError("cd-design-error", "");
    $("cd-design-btn").disabled = true;
    api
      .design(Object.assign(outfitBase(), { pieces }))
      .then((job) =>
        pollJob(
          job.id,
          "cd-design",
          (done) => {
            $("cd-design-btn").disabled = false;
            onDone(done.result.pieces);
          },
          (err) => {
            $("cd-design-btn").disabled = false;
            showError("cd-design-error", err);
          }
        )
      )
      .catch((err) => {
        $("cd-design-btn").disabled = false;
        showError("cd-design-error", err.message);
      });
  }

  function wireDesign() {
    $("cd-outfit").addEventListener("change", renderPieces);
    $("cd-outerwear").addEventListener("change", renderPieces);
    $("cd-design-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const separates = $("cd-outfit").value !== "dress";
      const pieces = activePieces()
        .filter((p) => !separates || p === "outerwear" || ensureValues(p).include)
        .map(pieceInput);
      if (!pieces.length) {
        showError("cd-design-error", "tick at least one piece to design");
        return;
      }
      runDesign(pieces, (results) => {
        designs = {};
        designOrder = [];
        results.forEach((r) => {
          designs[r.piece] = Object.assign(r, { chosen: 0 });
          designOrder.push(r.piece);
        });
        renderDesigns();
      });
    });
  }

  // ---- designs ------------------------------------------------------------
  function renderDesigns() {
    const box = $("cd-designs");
    box.innerHTML = "";
    designOrder.forEach((piece) => {
      const d = designs[piece];
      const card = el("div", "cd-design");
      card.appendChild(el("h4", null, d.name));
      card.appendChild(el("p", "studio-note", d.description));
      const grid = el("div", "cd-variants");
      d.variants.forEach((variant, i) => {
        const button = el("button", "cd-variant");
        button.type = "button";
        button.classList.toggle("is-chosen", i === d.chosen);
        const img = document.createElement("img");
        img.src = variant.data_url;
        img.alt = `${d.name} design ${i + 1}`;
        button.appendChild(img);
        button.addEventListener("click", () => {
          d.chosen = i;
          renderDesigns();
        });
        grid.appendChild(button);
      });
      card.appendChild(grid);
      const actions = el("div", "cd-design-actions");
      const redo = el("button", "hub-secondary bd-inline", "Redesign this piece");
      redo.type = "button";
      redo.addEventListener("click", () =>
        runDesign([pieceInput(piece)], (results) => {
          designs[piece] = Object.assign(results[0], { chosen: 0 });
          renderDesigns();
        })
      );
      actions.appendChild(redo);
      const link = el("a", "hub-secondary bd-inline", "Download the chosen design");
      link.href = d.variants[d.chosen].data_url;
      link.download = d.variants[d.chosen].filename;
      actions.appendChild(link);
      card.appendChild(actions);
      box.appendChild(card);
    });
    box.hidden = designOrder.length === 0;
    updateTryonPanel();
  }

  // ---- step 3: try-on -----------------------------------------------------
  function updateTryonPanel() {
    $("cd-tryon").hidden = !(designOrder.length && photoUrl);
  }

  function wireTryon() {
    $("cd-tryon-btn").addEventListener("click", () => {
      showError("cd-tryon-error", "");
      if (!photoUrl) {
        showError("cd-tryon-error", "upload your photo first (step 1)");
        return;
      }
      const garments = designOrder.map((piece) => ({
        piece,
        image: designs[piece].variants[designs[piece].chosen].data_url,
        description: designs[piece].description,
        length: designs[piece].options.length,
      }));
      $("cd-tryon-btn").disabled = true;
      $("cd-tryon-result").hidden = true;
      api
        .tryon({ photo: photoUrl, garments, mask_mode: $("cd-mask").value, upscale: $("cd-upscale").checked })
        .then((job) =>
          pollJob(
            job.id,
            "cd-tryon",
            (done) => {
              $("cd-tryon-btn").disabled = false;
              renderTryon(done.result);
            },
            (err) => {
              $("cd-tryon-btn").disabled = false;
              showError("cd-tryon-error", err);
            }
          )
        )
        .catch((err) => {
          $("cd-tryon-btn").disabled = false;
          showError("cd-tryon-error", err.message);
        });
    });
  }

  function renderTryon(result) {
    $("cd-before").src = photoUrl;
    $("cd-after").src = result.image.data_url;
    $("cd-download").href = result.image.data_url;
    $("cd-download").download = result.image.filename;
    $("cd-tryon-notes").textContent = (result.notes || []).join(" ");
    const steps = $("cd-steps");
    steps.innerHTML = "";
    result.steps.forEach((step) => {
      [
        [step.mask.data_url, `${step.piece}: area repainted (${step.mask_source} mask)`],
        [step.image.data_url, `after the ${step.piece}`],
      ].forEach(([src, caption]) => {
        const fig = el("div", "cd-step");
        const img = document.createElement("img");
        img.src = src;
        img.alt = caption;
        fig.appendChild(img);
        fig.appendChild(el("span", null, caption));
        steps.appendChild(fig);
      });
    });
    $("cd-tryon-result").hidden = false;
  }

  // ---- open / reset -------------------------------------------------------
  function resetView() {
    ["cd-analysis", "cd-designs", "cd-tryon", "cd-tryon-result"].forEach((id) => ($(id).hidden = true));
    ["cd-analyze-error", "cd-design-error", "cd-tryon-error"].forEach((id) => showError(id, ""));
    $("cd-photo").value = "";
    $("cd-photo-preview").hidden = true;
    $("cd-analyze-btn").disabled = true;
    photoUrl = null;
    analysis = null;
    pieceValues = {};
    designs = {};
    designOrder = [];
  }

  async function onOpen() {
    resetView();
    try {
      cfg = await api.config();
    } catch (err) {
      showError("cd-analyze-error", `could not load Clothes Designer: ${err.message}`);
      return;
    }
    $("cd-note").textContent = cfg.note;
    fillSelect($("cd-cut"), cfg.cuts, "unisex");
    fillSelect($("cd-occasion"), cfg.occasions, "everyday");
    fillSelect($("cd-style"), cfg.styles, "classic");
    const counts = [];
    for (let n = 1; n <= cfg.max_variants; n += 1) counts.push(String(n));
    fillSelect($("cd-variants"), counts, String(cfg.default_variants));
    $("cd-mask").value = cfg.default_mask_mode;
    renderPieces();
  }

  function init() {
    if (initialized) return;
    initialized = true;
    wirePhoto();
    wireDesign();
    wireTryon();
  }

  document.addEventListener("atelier:switch", (e) => {
    if (e.detail && e.detail.module === "clothes_designer") {
      init();
      onOpen();
    }
  });

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.clothesDesigner = { onOpen };
})(window);
