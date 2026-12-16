/*
 * atelier_brand_designer.js -- Atelier -> Brand Designer (2026-12-08).
 *
 * Drives #view-brand_designer against backend/products/atelier/brand_designer:
 *   GET  /config         styles, moods, fonts, placements, the honest note
 *   POST /concept        the VLM writes a concept (job, polled)
 *   POST /logos          Flux draws text-free marks (job, polled)
 *   POST /kit            the Pillow kit (answered directly)
 *
 * Three steps on one page: the brief -> the concept and logo marks -> the kit.
 * Nothing loads until a button is pressed. Plain JS, no build, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/brand_designer";
  const POLL_MS = 500;
  const MAX_MOODS = 3;
  const DEFAULT_PALETTE = ["#2C5BE8", "#7FA7FF", "#FF6B4A", "#111827", "#F5F7FB"];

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
    concept: (body) => postJSON(`${BASE}/concept`, body),
    logos: (body) => postJSON(`${BASE}/logos`, body),
    kit: (body) => postJSON(`${BASE}/kit`, body),
  };

  let cfg = null;
  let initialized = false;
  let moods = [];
  let concept = null;
  let palette = DEFAULT_PALETTE.slice();
  let chosenLogo = null;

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
  function fillSelect(select, items, selected) {
    select.innerHTML = "";
    items.forEach((item) => {
      const option = el("option", null, item.name);
      option.value = item.id;
      if (item.id === selected) option.selected = true;
      select.appendChild(option);
    });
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

  // ---- step 1: the brief ---------------------------------------------------
  function renderMoods() {
    const box = $("bd-moods");
    box.innerHTML = "";
    cfg.moods.forEach((mood) => {
      const chip = el("button", "bd-chip", mood);
      chip.type = "button";
      chip.classList.toggle("is-active", moods.includes(mood));
      chip.setAttribute("aria-pressed", String(moods.includes(mood)));
      chip.addEventListener("click", () => {
        if (moods.includes(mood)) moods = moods.filter((m) => m !== mood);
        else if (moods.length < MAX_MOODS) moods.push(mood);
        renderMoods();
      });
      box.appendChild(chip);
    });
  }

  function wireBrief() {
    $("bd-concept-form").addEventListener("submit", (e) => {
      e.preventDefault();
      showError("bd-concept-error", "");
      const product = $("bd-product").value.trim();
      if (!product) {
        showError("bd-concept-error", "describe the product first (what it is)");
        return;
      }
      $("bd-concept-btn").disabled = true;
      api
        .concept({
          product,
          name: $("bd-name").value.trim(),
          audience: $("bd-audience").value.trim(),
          colours: $("bd-colours").value.trim(),
          tagline: $("bd-tagline").value.trim(),
          style: $("bd-style").value,
          moods,
        })
        .then((job) =>
          pollJob(
            job.id,
            "bd-concept",
            (done) => {
              $("bd-concept-btn").disabled = false;
              showConcept(done.result.concept);
            },
            (err) => {
              $("bd-concept-btn").disabled = false;
              showError("bd-concept-error", err);
            }
          )
        )
        .catch((err) => {
          $("bd-concept-btn").disabled = false;
          showError("bd-concept-error", err.message);
        });
    });
    $("bd-skip-btn").addEventListener("click", () => {
      showConcept({
        name: $("bd-name").value.trim(),
        name_ideas: [],
        taglines: $("bd-tagline").value.trim() ? [$("bd-tagline").value.trim()] : [],
        palette: DEFAULT_PALETTE.map((hex) => ({ hex })),
        font: cfg.default_font,
        logo_ideas: [],
        voice: "",
      });
    });
  }

  // ---- step 2: concept + logos --------------------------------------------
  function chipRow(boxId, values, onPick) {
    const box = $(boxId);
    box.innerHTML = "";
    values.forEach((value) => {
      const chip = el("button", "bd-chip", value);
      chip.type = "button";
      chip.addEventListener("click", () => onPick(value));
      box.appendChild(chip);
    });
  }

  function renderPalette() {
    const box = $("bd-palette");
    box.innerHTML = "";
    palette.forEach((hex, i) => {
      const swatch = el("label", "bd-swatch");
      const input = document.createElement("input");
      input.type = "color";
      input.value = hex.toLowerCase();
      input.addEventListener("input", () => {
        palette[i] = input.value.toUpperCase();
      });
      swatch.appendChild(input);
      swatch.appendChild(el("span", null, (cfg.palette_roles[i] || "extra").replace(/^./, (c) => c.toUpperCase())));
      box.appendChild(swatch);
    });
  }

  function renderIdeas(ideas) {
    const box = $("bd-ideas");
    box.innerHTML = "";
    ideas.forEach((idea, i) => {
      const card = el("button", "bd-idea");
      card.type = "button";
      card.appendChild(el("strong", null, idea.title));
      card.appendChild(el("span", null, idea.description || idea.prompt));
      card.addEventListener("click", () => {
        box.querySelectorAll(".bd-idea").forEach((n) => n.classList.remove("is-active"));
        card.classList.add("is-active");
        $("bd-idea").value = idea.prompt;
      });
      if (i === 0) {
        card.classList.add("is-active");
        $("bd-idea").value = idea.prompt;
      }
      box.appendChild(card);
    });
  }

  function showConcept(result) {
    concept = result;
    $("bd-concept").hidden = false;
    $("bd-final-name").value = result.name || "";
    $("bd-final-tagline").value = (result.taglines || [])[0] || "";
    chipRow("bd-name-ideas", result.name_ideas || [], (v) => ($("bd-final-name").value = v));
    chipRow("bd-taglines", result.taglines || [], (v) => ($("bd-final-tagline").value = v));
    palette = (result.palette || []).map((c) => c.hex);
    if (palette.length < 2) palette = DEFAULT_PALETTE.slice();
    renderPalette();
    $("bd-font").value = result.font || cfg.default_font;
    $("bd-voice").textContent = result.voice ? `Brand voice: ${result.voice}` : "";
    renderIdeas(result.logo_ideas || []);
    $("bd-concept").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function chooseLogo(dataUrl, button) {
    chosenLogo = dataUrl;
    document.querySelectorAll("#bd-candidates .bd-candidate").forEach((n) => n.classList.remove("is-chosen"));
    if (button) button.classList.add("is-chosen");
    $("bd-chosen").src = dataUrl;
    $("bd-kit").hidden = false;
  }

  function addCandidates(candidates) {
    const box = $("bd-candidates");
    candidates.forEach((candidate) => {
      const button = el("button", "bd-candidate");
      button.type = "button";
      button.title = "Use this mark";
      const img = document.createElement("img");
      img.src = candidate.data_url;
      img.alt = "Logo mark candidate";
      button.appendChild(img);
      button.addEventListener("click", () => chooseLogo(candidate.data_url, button));
      box.prepend(button);
    });
  }

  function wireLogos() {
    $("bd-logos-btn").addEventListener("click", () => {
      showError("bd-logos-error", "");
      const idea = $("bd-idea").value.trim();
      if (!idea) {
        showError("bd-logos-error", "describe what the mark should show (or pick an idea above)");
        return;
      }
      $("bd-logos-btn").disabled = true;
      api
        .logos({
          idea,
          name: $("bd-final-name").value.trim(),
          style: $("bd-style").value,
          moods,
          palette: palette.slice(0, 3),
          count: parseInt($("bd-count").value, 10),
        })
        .then((job) =>
          pollJob(
            job.id,
            "bd-logos",
            (done) => {
              $("bd-logos-btn").disabled = false;
              $("bd-logos-btn").textContent = "Draw more";
              addCandidates(done.result.candidates);
            },
            (err) => {
              $("bd-logos-btn").disabled = false;
              showError("bd-logos-error", err);
            }
          )
        )
        .catch((err) => {
          $("bd-logos-btn").disabled = false;
          showError("bd-logos-error", err.message);
        });
    });
    $("bd-own-logo").addEventListener("change", async () => {
      const file = $("bd-own-logo").files[0];
      if (!file) return;
      try {
        const url = await fileToDataUrl(file);
        addCandidates([{ data_url: url }]);
        chooseLogo(url, $("bd-candidates").firstElementChild);
      } catch (err) {
        showError("bd-logos-error", err.message);
      }
      $("bd-own-logo").value = "";
    });
  }

  // ---- step 3: kit --------------------------------------------------------
  function wireKit() {
    $("bd-scale").addEventListener("input", () => {
      $("bd-scale-value").textContent = Math.round(parseFloat($("bd-scale").value) * 100) + "%";
    });
    $("bd-kit-btn").addEventListener("click", async () => {
      showError("bd-kit-error", "");
      const name = $("bd-final-name").value.trim();
      if (!chosenLogo) {
        showError("bd-kit-error", "choose a logo mark first");
        return;
      }
      if (!name) {
        showError("bd-kit-error", "the brand name is required for the kit");
        return;
      }
      let photo = null;
      const file = $("bd-product-photo").files[0];
      try {
        if (file) photo = await fileToDataUrl(file);
      } catch (err) {
        showError("bd-kit-error", err.message);
        return;
      }
      $("bd-kit-btn").disabled = true;
      $("bd-kit-btn").textContent = "Building…";
      api
        .kit({
          logo: chosenLogo,
          name,
          tagline: $("bd-final-tagline").value.trim(),
          palette: palette.map((hex) => ({ hex })),
          font: $("bd-font").value,
          voice: (concept && concept.voice) || "",
          style: $("bd-style").value,
          product_photo: photo,
          placement: $("bd-placement").value,
          logo_scale: parseFloat($("bd-scale").value),
        })
        .then(renderKit)
        .catch((err) => showError("bd-kit-error", err.message))
        .finally(() => {
          $("bd-kit-btn").disabled = false;
          $("bd-kit-btn").textContent = "Build brand kit";
        });
    });
  }

  function renderKit(kit) {
    $("bd-zip").href = kit.zip.data_url;
    $("bd-zip").download = kit.zip.filename;
    $("bd-kit-notes").textContent = (kit.notes || []).join(" ");
    const box = $("bd-files");
    box.innerHTML = "";
    kit.files.forEach((file) => {
      const card = el("div", "bd-file");
      if (file.mime.startsWith("image/")) {
        const img = document.createElement("img");
        img.src = file.data_url;
        img.alt = file.label;
        card.appendChild(img);
      }
      card.appendChild(el("span", null, file.label));
      const link = el("a", null, `Download ${file.filename}`);
      link.href = file.data_url;
      link.download = file.filename;
      card.appendChild(link);
      box.appendChild(card);
    });
    $("bd-kit-result").hidden = false;
  }

  // ---- open / reset -------------------------------------------------------
  function resetView() {
    ["bd-concept", "bd-kit", "bd-kit-result"].forEach((id) => ($(id).hidden = true));
    ["bd-concept-error", "bd-logos-error", "bd-kit-error"].forEach((id) => showError(id, ""));
    $("bd-candidates").innerHTML = "";
    $("bd-files").innerHTML = "";
    $("bd-logos-btn").textContent = "Draw logo marks";
    concept = null;
    chosenLogo = null;
    moods = [];
    palette = DEFAULT_PALETTE.slice();
  }

  async function onOpen() {
    resetView();
    try {
      cfg = await api.config();
    } catch (err) {
      showError("bd-concept-error", `could not load Brand Designer: ${err.message}`);
      return;
    }
    $("bd-note").textContent = cfg.note;
    fillSelect($("bd-style"), cfg.logo_styles, cfg.default_logo_style);
    fillSelect(
      $("bd-font"),
      cfg.fonts.map((f) => ({ id: f.id, name: f.title === "built-in" ? `${f.name} (built-in font)` : f.name })),
      cfg.default_font
    );
    fillSelect(
      $("bd-placement"),
      cfg.placements.map((p) => ({ id: p, name: p.replace("-", " ") })),
      "center"
    );
    const counts = [];
    for (let n = 1; n <= cfg.max_candidates; n += 1) counts.push({ id: String(n), name: String(n) });
    fillSelect($("bd-count"), counts, String(cfg.default_candidates));
    renderMoods();
  }

  function init() {
    if (initialized) return;
    initialized = true;
    wireBrief();
    wireLogos();
    wireKit();
  }

  document.addEventListener("atelier:switch", (e) => {
    if (e.detail && e.detail.module === "brand_designer") {
      init();
      onOpen();
    }
  });

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.brandDesigner = { onOpen };
})(window);
