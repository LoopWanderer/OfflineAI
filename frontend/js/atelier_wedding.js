/*
 * atelier_wedding.js -- the Wedding sub-module view (Task 6.5).
 *
 * Drives the #view-wedding section of frontend/pages/atelier.html against
 * backend/products/atelier/wedding/service.py. Four lifecycle tabs (§7.2):
 *
 *   Plan       POST /plan (VLM checklist/timeline/budget) + /chat (SSE) + guests CSV
 *   Invite     POST /invitation (Flux background + Pillow overlay)
 *   Photos     POST /photo (reused Image Studio restore/retouch/bg recipes)
 *   Music      POST /music (ACE-Step wedding-tuned presets)
 *
 * (The Keepsakes talking-photo tab was removed on 2026-12-08.)
 *
 * Each Atelier sub-module is its OWN product-scope; switching away wipes this
 * one's session server-side, so this view resets on the "atelier:switch" event.
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/wedding";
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
  function putJSON(path, body) {
    return requestJSON(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  const api = {
    config: () => requestJSON(`${BASE}/config`),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
    plans: () => requestJSON(`${BASE}/plans`),
    plan: (id) => requestJSON(`${BASE}/plan/${encodeURIComponent(id)}`),
    authorPlan: (body) => postJSON(`${BASE}/plan`, body),
    updatePlan: (id, plan) => putJSON(`${BASE}/plan/${encodeURIComponent(id)}`, { plan }),
    deletePlan: (id) => requestJSON(`${BASE}/plan/${encodeURIComponent(id)}`, { method: "DELETE" }),
    exportPlan: (id) => requestJSON(`${BASE}/plan/${encodeURIComponent(id)}/export`),
    importPlan: (plan) => postJSON(`${BASE}/plan/import`, { plan }),
    guests: () => requestJSON(`${BASE}/guests`),
    putGuests: (guests) => putJSON(`${BASE}/guests`, { guests }),
    importGuests: (csv) => postJSON(`${BASE}/guests/import`, { csv }),
    exportGuests: () => requestJSON(`${BASE}/guests/export`),
    invitation: (body) => postJSON(`${BASE}/invitation`, body),
    photo: (body) => postJSON(`${BASE}/photo`, body),
    music: (body) => postJSON(`${BASE}/music`, body),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null;
  let guests = [];
  let initialized = false;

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
    window.OfflineAI.showCancel(progressEl, jobId);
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
  // Tabs
  // =======================================================================
  function wireTabs() {
    const tabs = Array.from(document.querySelectorAll(".wed-tab"));
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const name = tab.dataset.wtab;
        tabs.forEach((t) => {
          const on = t === tab;
          t.classList.toggle("is-active", on);
          t.setAttribute("aria-selected", String(on));
        });
        document.querySelectorAll(".wed-panel").forEach((panel) => {
          panel.hidden = panel.id !== `wed-panel-${name}`;
        });
      });
    });
  }

  // =======================================================================
  // Config -> populate the selects
  // =======================================================================
  async function loadConfig() {
    cfg = await api.config();

    fillSelect($("wed-plan-kind"), cfg.plan_kinds.map((k) => ({ value: k.id, label: k.label })), cfg.default_plan_kind);
    fillSelect($("wed-invite-style"), cfg.invite_styles.map((s) => ({ value: s.id, label: s.name })), cfg.default_invite_style);
    fillSelect($("wed-photo-preset"), cfg.photo_presets.map((p) => ({ value: p.id, label: p.name })), cfg.default_photo_preset);
    fillSelect($("wed-music-preset"), cfg.music_presets.map((m) => ({ value: m.id, label: m.name })), cfg.default_music_preset);

    const bounds = cfg.music_bounds || {};
    const dur = $("wed-music-duration");
    if (dur) {
      dur.min = bounds.min_s || 5;
      dur.max = bounds.max_s || 180;
      dur.value = bounds.default_s || 60;
    }
    if ($("wed-photo-note")) $("wed-photo-note").textContent = cfg.photo_note || "";
    if ($("wed-music-mp3-note")) $("wed-music-mp3-note").textContent = cfg.mp3_note || "";
    updatePhotoFields();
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

  // =======================================================================
  // PLAN tab
  // =======================================================================
  function wirePlan() {
    $("wed-plan-form").addEventListener("submit", (e) => {
      e.preventDefault();
      showError("wed-plan-error", "");
      const body = {
        kind: $("wed-plan-kind").value,
        couple: $("wed-plan-couple").value.trim(),
        date: $("wed-plan-date").value.trim(),
        notes: $("wed-plan-notes").value.trim(),
      };
      const g = parseInt($("wed-plan-guests").value, 10);
      if (!Number.isNaN(g)) body.guest_count = g;
      $("wed-plan-btn").disabled = true;
      api
        .authorPlan(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "wed-plan-progress", fillId: "wed-plan-fill", phaseId: "wed-plan-phase" },
            (done) => {
              $("wed-plan-btn").disabled = false;
              refreshPlans().then(() => openPlanById(done.result.plan.id));
            },
            (err) => {
              $("wed-plan-btn").disabled = false;
              showError("wed-plan-error", err);
            }
          )
        )
        .catch((err) => {
          $("wed-plan-btn").disabled = false;
          showError("wed-plan-error", err.message);
        });
    });

    $("wed-plan-import").addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      file
        .text()
        .then((text) => api.importPlan(JSON.parse(text)))
        .then(() => refreshPlans())
        .catch((err) => showError("wed-plan-error", `import failed: ${err.message}`));
      e.target.value = "";
    });

    $("wed-plan-back").addEventListener("click", (e) => {
      e.preventDefault();
      $("wed-plan-view").hidden = true;
    });
  }

  async function refreshPlans() {
    const { plans } = await api.plans();
    const list = $("wed-plan-list");
    list.innerHTML = "";
    $("wed-plans-empty").hidden = plans.length > 0;
    plans.forEach((p) => {
      const li = el("li", "lt-course-card");
      const title = el("button", "lt-course-open", p.title || p.kind);
      title.addEventListener("click", () => openPlanById(p.id));
      const meta = el("span", "lt-course-meta", planCardMeta(p));
      const del = el("button", "hub-secondary", "Delete");
      del.addEventListener("click", () => api.deletePlan(p.id).then(() => refreshPlans()));
      li.append(title, meta, del);
      list.appendChild(li);
    });
  }

  function planCardMeta(p) {
    const s = p.summary || {};
    if (p.kind === "budget") return `budget · ${s.item_count || 0} items · est ${money(s.total_estimate)}`;
    if (p.kind === "checklist") return `checklist · ${s.done || 0}/${s.item_count || 0} done`;
    return `${p.kind} · ${s.item_count || 0} items`;
  }
  function money(n) {
    // Without a sign: the app doesn't know whether the offers are in euros or dollars (KI-211).
    if (n == null) return "—";
    return Number(n).toLocaleString();
  }

  async function openPlanById(id) {
    const plan = await api.plan(id);
    renderPlan(plan);
    $("wed-plan-view").hidden = false;
    $("wed-plan-view").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderPlan(plan) {
    $("wed-plan-title").textContent = plan.title || plan.kind;
    const s = plan.summary || {};
    $("wed-plan-meta").textContent =
      plan.kind === "budget"
        ? totals(s.total_estimate, s.total_actual)
        : `${s.section_count || 0} sections · ${s.item_count || 0} items`;
    const host = $("wed-plan-table");
    host.innerHTML = "";
    host.dataset.planId = plan.id;
    host.dataset.kind = plan.kind;
    host.leftOver = plan.left_over || [];
    if (plan.kind === "budget") host.appendChild(el("p", "studio-note wed-left-over"));
    plan.sections.forEach((section, si) => {
      host.appendChild(el("h4", "wed-section-title", section.title));
      const table = el("table", "wed-table");
      if (plan.kind === "budget") {
        const head = el("tr");
        ["Item", "Price", "Number", "", "Estimate", "Actual", "Notes"].forEach((name) =>
          head.appendChild(el("th", null, name)));
        table.appendChild(el("thead")).appendChild(head);
      }
      section.items.forEach((item, ii) => {
        const tr = el("tr");
        tr.dataset.section = si;
        tr.dataset.item = ii;
        if (plan.kind === "checklist") {
          tr.appendChild(checkboxCell(item.done, "done"));
          tr.appendChild(inputCell(item.task, "task"));
          tr.appendChild(inputCell(item.due || "", "due", "when"));
        } else if (plan.kind === "timeline") {
          tr.appendChild(inputCell(item.time, "time", "time"));
          tr.appendChild(inputCell(item.activity, "activity", "activity"));
        } else {
          budgetRow(tr, item);
        }
        table.appendChild(tr);
        if (plan.kind === "budget" && (item.menu || item.ask || item.double || item.price_of)) choiceRow(table, tr, item);
      });
      host.appendChild(table);
    });
    if (plan.kind === "budget") {
      host.dataset.guests = plan.guest_count || "";
      showChoices();
      showLeftOver();
      const add = host.appendChild(el("button", "hub-secondary wed-add-line", "Add a line"));
      add.type = "button";
      add.addEventListener("click", addLine);
      host.appendChild(el("p", "studio-note",
        "The app works out the estimate from price and number. An estimate you typed yourself " +
        "stays as it is. Empty it to have it worked out again."));
    }
  }

  function totals(estimate, actual) {
    return `Estimated total ${money(estimate)} · actual ${money(actual)}`;
  }
  /** The totals above the table, from what its fields say now. An offer the couple left out
      isn't in the estimate; what was really paid always counts. */
  function showTotals() {
    const sum = (name, rows) =>
      Math.round(rows.reduce((all, tr) => all + numberIn(tr, name), 0) * 100) / 100;
    const lines = budgetLines();
    $("wed-plan-meta").textContent = totals(
      sum("estimate", lines.filter((tr) => !tr.dataset.leftOut)), sum("actual", lines));
  }
  const budgetLines = () => [...$("wed-plan-table").querySelectorAll("tr[data-item]")];

  /** An empty line at the end of the table, counted like any other (KI-219, the owner's answer
      BO). It joins the last section when the plan is saved; left empty, it isn't saved. */
  function addLine() {
    const tables = $("wed-plan-table").querySelectorAll("table.wed-table");
    const table = tables[tables.length - 1];
    const last = [...table.querySelectorAll("tr[data-item]")].pop();
    const tr = el("tr");
    tr.dataset.section = last ? last.dataset.section : String(tables.length - 1);
    tr.dataset.item = last ? String(+last.dataset.item + 1) : "0";
    tr.dataset.added = "1";
    budgetRow(tr, { category: "", estimate: "", actual: "", notes: "" });
    table.appendChild(tr);
    tr.querySelector("input[data-field=category]").focus();
    showTotals();
  }
  const numberIn = (tr, name) => parseFloat(tr.querySelector(`input[data-field=${name}]`).value) || 0;

  // ---- what there is to choose from: the guests' menus, and two offers for one thing (KI-241,
  //      the owner's answer BC). Marked when the plan is made (`wedding/choices.py`); here the
  //      sentences follow what the fields say. No number is changed here. ----
  function choiceRow(table, tr, item) {
    if (item.menu) tr.dataset.menu = item.menu;
    if (item.ask) tr.dataset.ask = item.ask;
    if (item.double) tr.dataset.double = item.double;
    if (item.left_out) tr.dataset.leftOut = "1";
    if (item.ask === "headcount") tr.dataset.unit = item.unit;
    if (item.price_of) tr.priceOf = item.price_of; // KI-271: until the price is changed
    const row = el("tr", "wed-choice-row");
    const cell = row.appendChild(el("td"));
    cell.colSpan = 7;
    cell.appendChild(el("span", "wed-choice-text"));
    if (item.double) {
      const button = cell.appendChild(el("button", "hub-secondary wed-choice-btn"));
      button.type = "button";
      button.addEventListener("click", () => {
        if (tr.dataset.leftOut) delete tr.dataset.leftOut;
        else sameThing(tr).forEach((other) => { other.dataset.leftOut = "1"; });
        showChoices();
        showTotals();
      });
    }
    table.appendChild(row);
    // Their own number now: nothing is left to ask about it.
    const asked = item.ask !== "hours" ? ["quantity"] : ["notes", item.hours != null ? "hours" : "quantity"];
    asked.forEach((name) =>
      tr.querySelector(`input[data-field=${name}]`).addEventListener("input", () => delete tr.dataset.ask));
    tr.querySelector("input[data-field=price]").addEventListener("input", () => delete tr.priceOf);
    tr.addEventListener("input", showChoices);
    tr.addEventListener("change", showChoices);
  }
  const sameThing = (tr) =>
    budgetLines().filter((other) => other !== tr && tr.dataset.double && other.dataset.double === tr.dataset.double);

  function showChoices() {
    const name = (tr) => tr.querySelector("input[data-field=category]").value.trim();
    const quoted = (tr) => `“${name(tr)}” (${money(numberIn(tr, "estimate"))})`;
    const listed = (texts) => texts.length < 2 ? texts.join("") : `${texts.slice(0, -1).join(", ")} and ${texts[texts.length - 1]}`;
    const lines = budgetLines();
    const guests = parseFloat($("wed-plan-table").dataset.guests) || 0;
    const menus = lines.filter((tr) => tr.dataset.menu && !tr.dataset.leftOut);
    const mains = menus.filter((tr) => tr.dataset.menu === "main");
    const specials = menus.filter((tr) => tr.dataset.menu === "special" && numberIn(tr, "quantity") > 0);
    const together = menus.reduce((all, tr) => all + numberIn(tr, "quantity"), 0);

    function aboutNumbers(tr) {
      const said = [];
      if (tr === mains[0] && guests) {
        if (together !== guests) {
          said.push(`All menus together are ${money(together)}, but ${money(guests)} guests come. Please check the numbers.`);
        } else if (mains.length === 1 && specials.length) {
          said.push(`${money(guests)} guests, less ${listed(specials.map((s) => `${money(numberIn(s, "quantity"))} (${name(s)})`))}.`);
        }
      }
      if (tr.dataset.ask === "number") {
        said.push(numberIn(tr, "quantity") > 0
          ? "Your notes don't say how many guests need this menu. Please check the number."
          : "Nobody said how many guests need this menu, so it isn't in the total. If some do, put in how many, and take them off the main menu.");
      } else if (tr.dataset.ask === "guests") {
        said.push("Nobody said how many guests come, so the special menus weren't taken off this number. Please check it.");
      } else if (tr.dataset.ask === "twice") {
        said.push("The app can't tell which line these guests are to be taken off. Please check that nobody is counted twice.");
      } else if (tr.dataset.ask === "hours") {
        said.push("The note names a different number of hours than this sum uses. Please check which is right.");
      } else if (tr.dataset.ask === "tables") {
        const tables = numberIn(tr, "quantity");
        said.push(`This stands on the tables, so the app counts one for each: ${money(tables)} table${tables === 1 ? "" : "s"}. ` +
          "If you need more, change the number.");
      } else if (tr.dataset.ask === "one") {
        said.push("There is only one of these at a wedding, so the app counts it once. If you need more, change the number.");
      } else if (tr.dataset.ask === "headcount") {
        const count = numberIn(tr, "quantity");
        const what = { guest: "guest", table: "table" }[tr.dataset.unit];
        said.push(what
          ? `Nobody said how many guests come, so this is counted for ${money(count)} ${what}${count === 1 ? "" : "s"}. ` +
            "Please check the number."
          : "Nobody said how many guests come, and this number may depend on it. Please check it.");
      }
      if (tr.priceOf) {
        const p = tr.priceOf;
        said.push(`Your offers give this price for “${p.thing}”, but this line says “${p.named}”, which costs ${p.its_price}. ` +
          "Please check the price.");
      }
      return said;
    }
    function aboutDoubles(tr) {
      const others = sameThing(tr);
      if (tr.dataset.leftOut) return ["Left out of the total."];
      const counted = others.filter((other) => !other.dataset.leftOut);
      if (!counted.length) return [];
      return [`Is this the same thing as ${listed(counted.map(quoted))}? ${counted.length > 1 ? "All of them" : "Both"} are in the total.`];
    }

    lines.forEach((tr) => {
      tr.classList.toggle("wed-left-out", !!tr.dataset.leftOut);
      const row = tr.nextElementSibling;
      if (!row || !row.classList.contains("wed-choice-row")) return;
      const doubles = aboutDoubles(tr);
      const said = [...aboutNumbers(tr), ...doubles].join(" ");
      row.querySelector(".wed-choice-text").textContent = said;
      const button = row.querySelector(".wed-choice-btn");
      if (button) {
        button.hidden = !doubles.length;
        button.textContent = tr.dataset.leftOut ? "Count it too" : "Keep only this one";
        button.setAttribute("aria-label", `${button.textContent}: ${name(tr)}`);
      }
      row.hidden = !said;
    });
  }

  // ---- what the offers have a price for and no line is (KI-265). Found when the plan is made
  //      (`wedding/left_over.py`); here a thing goes as soon as somebody has made a line of it:
  //      a line with a new name that says it, or has its price. ----
  const plainName = (text) => String(text || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const lineName = (tr) => plainName(tr.querySelector("input[data-field=category]").value);
  function leftOver() {
    const renamed = budgetLines().filter((tr) => lineName(tr) !== tr.dataset.was);
    return $("wed-plan-table").leftOver.filter((thing) => !renamed.some((tr) =>
      lineName(tr).includes(plainName(thing.name)) || numberIn(tr, "price") === thing.price));
  }
  function showLeftOver() {
    const note = $("wed-plan-table").querySelector(".wed-left-over");
    const listed = (things) => things.map((thing) => `${thing.name} (${thing.says})`).join(", ");
    const things = leftOver();
    const missing = things.filter((thing) => !thing.choice);
    const choices = things.filter((thing) => thing.choice);
    note.textContent = [
      missing.length ? `Priced in your offers, but not in this budget: ${listed(missing)}.` : "",
      choices.length ? `Other choices in your offers: ${listed(choices)}.` : "",
    ].filter(Boolean).join(" ");
    note.hidden = !things.length;
  }

  // ---- a budget line: price × number (× hours) = estimate (the owner's answer BA) ----
  function budgetRow(tr, item) {
    tr.appendChild(inputCell(item.category, "category", "line item"));
    tr.appendChild(numberCell(item.price, "price", "Price"));
    tr.appendChild(numberCell(item.quantity, "quantity", "Number"));
    const unit = tr.appendChild(el("td", "wed-sum-cell"));
    const before = unit.appendChild(el("span"));
    let hours = null;
    if (item.unit === "hour" && item.hours != null) {
      hours = unit.appendChild(numberInput(item.hours, "hours", "Hours"));
    }
    const after = unit.appendChild(el("span"));
    const estimate = tr.appendChild(numberCell(item.estimate, "estimate", "Estimate"));
    const other = estimate.appendChild(el("small", "wed-worked-out"));
    tr.appendChild(numberCell(item.actual != null ? item.actual : "", "actual", "Actual"));
    tr.appendChild(inputCell(item.notes || "", "notes", "notes"));

    const field = (name) => tr.querySelector(`input[data-field=${name}]`);
    const product = () => {
      const factors = [field("price"), field("quantity"), hours].filter(Boolean).map((i) => parseFloat(i.value));
      return factors.some((f) => Number.isNaN(f) || f < 0)
        ? null
        : Math.round(factors.reduce((a, b) => a * b, 1) * 100) / 100;
    };
    const differs = () => product() != null && Math.abs(product() - parseFloat(field("estimate").value || "0")) >= 0.01;
    // Somebody's own estimate: it isn't price × number, or there is no price it could come from.
    let own = product() == null ? Number(item.estimate) > 0 : differs();

    function show() {
      const count = parseFloat((hours || field("quantity")).value);
      const name = item.unit && item.unit !== "total" ? item.unit + (count === 1 ? "" : "s") : "";
      const adds = product() != null && !differs();
      before.textContent = hours ? "× " : name + (adds ? " =" : "");
      after.textContent = hours ? ` ${name}${adds ? " =" : ""}` : "";
      other.textContent = own && differs() ? `worked out: ${money(product())}` : "";
    }
    function workOut() {
      if (!own && product() != null) field("estimate").value = product();
      show();
    }
    [field("price"), field("quantity"), hours].filter(Boolean).forEach((i) => i.addEventListener("input", workOut));
    field("estimate").addEventListener("input", () => {
      own = field("estimate").value.trim() !== "";
      show();
    });
    field("estimate").addEventListener("change", workOut); // it was emptied: work it out again
    ["input", "change"].forEach((kind) => tr.addEventListener(kind, showTotals)); // after the ones above
    tr.dataset.was = lineName(tr);
    tr.addEventListener("input", showLeftOver);
    show();
  }

  function inputCell(value, field, placeholder) {
    const td = el("td");
    const input = el("input");
    input.type = "text";
    input.value = value == null ? "" : value;
    input.dataset.field = field;
    if (placeholder) input.placeholder = placeholder;
    td.appendChild(input);
    return td;
  }
  function numberInput(value, field, label) {
    const input = el("input");
    input.type = "number";
    input.min = "0";
    input.step = "any";
    input.value = value == null ? "" : value;
    input.dataset.field = field;
    input.setAttribute("aria-label", label);
    return input;
  }
  function numberCell(value, field, label) {
    const td = el("td", "wed-number-cell");
    td.appendChild(numberInput(value, field, label));
    return td;
  }
  function checkboxCell(checked, field) {
    const td = el("td", "wed-check-cell");
    const cb = el("input");
    cb.type = "checkbox";
    cb.checked = !!checked;
    cb.dataset.field = field;
    td.appendChild(cb);
    return td;
  }

  function collectPlan(plan) {
    const host = $("wed-plan-table");
    const kind = host.dataset.kind;
    const out = JSON.parse(JSON.stringify(plan));
    host.querySelectorAll("tr[data-item]").forEach((tr) => {
      const si = +tr.dataset.section;
      const ii = +tr.dataset.item;
      const added = !!tr.dataset.added; // KI-219: a line added on the page
      const item = added ? {} : out.sections[si].items[ii];
      tr.querySelectorAll("input").forEach((inp) => {
        const f = inp.dataset.field;
        if (inp.type === "checkbox") item[f] = inp.checked;
        else if (f === "estimate" || f === "actual") {
          const n = parseFloat(inp.value);
          item[f] = Number.isNaN(n) ? 0 : n;
        } else if (inp.type === "number") {
          const n = parseFloat(inp.value);
          if (Number.isNaN(n)) delete item[f]; // no price, or no number: that isn't 0
          else item[f] = n;
        } else item[f] = inp.value;
      });
      if (kind === "budget") {
        if (item.ask && !tr.dataset.ask) delete item.ask;
        if (item.price_of && !tr.priceOf) delete item.price_of;
        if (tr.dataset.leftOut) item.left_out = true;
        else delete item.left_out;
      }
      if (added) {
        const used = [...tr.querySelectorAll("input")].some((inp) => inp.value.trim() !== "");
        if (!used) return; // an empty line isn't saved
        if (!item.category.trim()) {
          tr.querySelector("input[data-field=category]").focus();
          throw new Error("a new line needs a name");
        }
        out.sections[si].items.push(item);
      }
    });
    if (kind === "budget") out.left_over = leftOver();
    return out;
  }

  function wirePlanActions() {
    $("wed-plan-save").addEventListener("click", () => {
      const id = $("wed-plan-table").dataset.planId;
      if (!id) return;
      api
        .plan(id)
        .then((plan) => api.updatePlan(id, collectPlan(plan)))
        .then((res) => {
          renderPlan(res.plan);
          refreshPlans();
        })
        .catch((err) => showError("wed-plan-error", `save failed: ${err.message}`));
    });
    $("wed-plan-export").addEventListener("click", () => {
      const id = $("wed-plan-table").dataset.planId;
      if (!id) return;
      api.exportPlan(id).then((p) => {
        const a = el("a");
        a.href = p.data_url;
        a.download = p.filename;
        a.click();
      });
    });
  }

  // =======================================================================
  // Planner chat (SSE)
  // =======================================================================
  function wireChat() {
    $("wed-chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("wed-chat-input");
      const message = input.value.trim();
      if (!message) return;
      input.value = "";
      appendChat("you", message);
      const bubble = appendChat("planner", "…");
      $("wed-chat-send").disabled = true;
      streamChat(message, bubble)
        .catch((err) => {
          bubble.textContent = `Error: ${err.message}`;
        })
        .finally(() => {
          $("wed-chat-send").disabled = false;
        });
    });
  }

  function appendChat(who, text) {
    const log = $("wed-chat-log");
    const row = el("div", `wed-chat-msg wed-chat-${who}`);
    row.appendChild(el("span", "wed-chat-who", who === "you" ? "You" : "Planner"));
    const body = el("span", "wed-chat-body", text);
    row.appendChild(body);
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return body;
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
          /* ignore a partial line */
        }
      }
      $("wed-chat-log").scrollTop = $("wed-chat-log").scrollHeight;
    }
  }

  function showSources(sources) {
    const el2 = $("wed-chat-sources");
    if (!sources || !sources.length) {
      el2.hidden = true;
      return;
    }
    const names = sources.map((s) => s.name || s.source || s).join(", ");
    el2.textContent = `Grounded on: ${names}`;
    el2.hidden = false;
  }

  // =======================================================================
  // Guest list
  // =======================================================================
  function wireGuests() {
    $("wed-guests-import").addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      file
        .text()
        .then((csv) => api.importGuests(csv))
        .then((res) => setGuests(res))
        .catch((err) => showError("wed-guests-error", `import failed: ${err.message}`));
      e.target.value = "";
    });
    $("wed-guests-add").addEventListener("click", () => {
      guests.push({ name: "", email: "", party_size: 1, rsvp: "pending", meal: "", table: "", notes: "" });
      renderGuests();
      saveGuests();
    });
    $("wed-guests-export").addEventListener("click", () => {
      api.exportGuests().then((p) => {
        const a = el("a");
        a.href = p.data_url;
        a.download = p.filename;
        a.click();
      });
    });
  }

  function setGuests(res) {
    guests = res.guests || [];
    renderGuestStats(res.stats);
    renderGuests();
    showError("wed-guests-error", "");
  }
  function renderGuestStats(stats) {
    stats = stats || { rows: guests.length, heads: 0, rsvp: {} };
    const r = stats.rsvp || {};
    $("wed-guests-stats").textContent = guests.length
      ? `${stats.rows} rows · ${stats.heads} heads · yes ${r.yes || 0} / no ${r.no || 0} / pending ${r.pending || 0}`
      : "No guests yet — import a CSV or add rows.";
  }
  function renderGuests() {
    const host = $("wed-guests-table");
    host.innerHTML = "";
    if (!guests.length) return;
    const table = el("table", "wed-table wed-guests");
    const head = el("tr");
    ["Name", "Email", "Party", "RSVP", "Meal", "Table", ""].forEach((h) => head.appendChild(el("th", null, h)));
    table.appendChild(head);
    guests.forEach((guest, gi) => {
      const tr = el("tr");
      tr.appendChild(guestInput(gi, "name", guest.name));
      tr.appendChild(guestInput(gi, "email", guest.email));
      tr.appendChild(guestInput(gi, "party_size", guest.party_size, "number"));
      tr.appendChild(guestRsvp(gi, guest.rsvp));
      tr.appendChild(guestInput(gi, "meal", guest.meal));
      tr.appendChild(guestInput(gi, "table", guest.table));
      const rm = el("td");
      const btn = el("button", "hub-secondary", "✕");
      btn.addEventListener("click", () => {
        guests.splice(gi, 1);
        renderGuests();
        saveGuests();
      });
      rm.appendChild(btn);
      tr.appendChild(rm);
      table.appendChild(tr);
    });
    host.appendChild(table);
  }
  function guestInput(gi, field, value, type) {
    const td = el("td");
    const input = el("input");
    input.type = type || "text";
    input.value = value == null ? "" : value;
    input.addEventListener("change", () => {
      guests[gi][field] = type === "number" ? parseInt(input.value, 10) || 1 : input.value;
      saveGuests();
    });
    td.appendChild(input);
    return td;
  }
  function guestRsvp(gi, value) {
    const td = el("td");
    const sel = el("select");
    ["pending", "yes", "no", "maybe"].forEach((v) => {
      const opt = el("option", null, v);
      opt.value = v;
      sel.appendChild(opt);
    });
    sel.value = value || "pending";
    sel.addEventListener("change", () => {
      guests[gi].rsvp = sel.value;
      saveGuests();
    });
    td.appendChild(sel);
    return td;
  }
  function saveGuests() {
    api
      .putGuests(guests)
      .then((res) => {
        guests = res.guests;
        renderGuestStats(res.stats);
      })
      .catch((err) => showError("wed-guests-error", err.message));
  }

  // =======================================================================
  // INVITE tab
  // =======================================================================
  function wireInvite() {
    $("wed-invite-form").addEventListener("submit", (e) => {
      e.preventDefault();
      showError("wed-invite-error", "");
      const names = $("wed-invite-names").value.trim();
      if (!names) {
        showError("wed-invite-error", "the couple's names are required");
        return;
      }
      const body = {
        couple_names: names,
        style: $("wed-invite-style").value,
        date: $("wed-invite-date").value.trim(),
        time: $("wed-invite-time").value.trim(),
        venue: $("wed-invite-venue").value.trim(),
        headline: $("wed-invite-headline").value.trim(),
        message: $("wed-invite-message").value.trim(),
        rsvp: $("wed-invite-rsvp").value.trim(),
      };
      $("wed-invite-btn").disabled = true;
      $("wed-invite-result").hidden = true;
      api
        .invitation(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "wed-invite-progress", fillId: "wed-invite-fill", phaseId: "wed-invite-phase" },
            (done) => {
              $("wed-invite-btn").disabled = false;
              $("wed-invite-image").src = done.result.invitation.data_url;
              triggerDownload($("wed-invite-download"), done.result.invitation);
              $("wed-invite-result").hidden = false;
            },
            (err) => {
              $("wed-invite-btn").disabled = false;
              showError("wed-invite-error", err);
            }
          )
        )
        .catch((err) => {
          $("wed-invite-btn").disabled = false;
          showError("wed-invite-error", err.message);
        });
    });
  }

  // =======================================================================
  // PHOTOS tab
  // =======================================================================
  function updatePhotoFields() {
    const preset = ($("wed-photo-preset") || {}).value;
    const info = (cfg.photo_presets || []).find((p) => p.id === preset) || {};
    const isReplace = preset === "replacebg";
    const isEnhance = preset === "enhance" || preset === "restore";
    $("wed-photo-prompt-wrap").hidden = !isReplace;
    const scaleLabel = $("wed-photo-scale").closest("label");
    if (scaleLabel) scaleLabel.hidden = !isEnhance;
  }

  function wirePhotos() {
    $("wed-photo-preset").addEventListener("change", updatePhotoFields);
    $("wed-photo-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showError("wed-photo-error", "");
      const file = $("wed-photo-file").files[0];
      if (!file) {
        showError("wed-photo-error", "choose a photo first");
        return;
      }
      let dataUrl;
      try {
        dataUrl = await fileToDataUrl(file);
      } catch (err) {
        showError("wed-photo-error", err.message);
        return;
      }
      const body = {
        preset: $("wed-photo-preset").value,
        image: dataUrl,
        prompt: $("wed-photo-prompt").value.trim(),
        scale: parseInt($("wed-photo-scale").value, 10) || 2,
      };
      $("wed-photo-btn").disabled = true;
      $("wed-photo-result").hidden = true;
      $("wed-photo-before").src = dataUrl;
      api
        .photo(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "wed-photo-progress", fillId: "wed-photo-fill", phaseId: "wed-photo-phase" },
            (done) => {
              $("wed-photo-btn").disabled = false;
              $("wed-photo-after").src = done.result.photo.data_url;
              triggerDownload($("wed-photo-download"), done.result.photo);
              $("wed-photo-result").hidden = false;
            },
            (err) => {
              $("wed-photo-btn").disabled = false;
              showError("wed-photo-error", err);
            }
          )
        )
        .catch((err) => {
          $("wed-photo-btn").disabled = false;
          showError("wed-photo-error", err.message);
        });
    });
  }

  // =======================================================================
  // MUSIC tab
  // =======================================================================
  function wireMusic() {
    $("wed-music-preset").addEventListener("change", () => {
      const preset = (cfg.music_presets || []).find((m) => m.id === $("wed-music-preset").value);
      if (preset) {
        $("wed-music-instrumental").checked = !!preset.instrumental;
        $("wed-music-duration").value = preset.duration_s;
      }
    });
    $("wed-music-form").addEventListener("submit", (e) => {
      e.preventDefault();
      showError("wed-music-error", "");
      const body = {
        preset: $("wed-music-preset").value,
        prompt: $("wed-music-prompt").value.trim(),
        duration_s: parseFloat($("wed-music-duration").value) || undefined,
        instrumental: $("wed-music-instrumental").checked,
      };
      $("wed-music-btn").disabled = true;
      $("wed-music-result").hidden = true;
      api
        .music(body)
        .then((job) =>
          pollJob(
            job.id,
            { progressId: "wed-music-progress", fillId: "wed-music-fill", phaseId: "wed-music-phase" },
            (done) => {
              $("wed-music-btn").disabled = false;
              $("wed-music-audio").src = done.result.song.data_url;
              triggerDownload($("wed-music-download"), done.result.song);
              $("wed-music-mp3-note").textContent = done.result.mp3_note || "";
              $("wed-music-result").hidden = false;
            },
            (err) => {
              $("wed-music-btn").disabled = false;
              showError("wed-music-error", err);
            }
          )
        )
        .catch((err) => {
          $("wed-music-btn").disabled = false;
          showError("wed-music-error", err.message);
        });
    });
  }

  // =======================================================================
  // Init + reset on sub-module switch
  // =======================================================================
  function resetView() {
    ["wed-plan-view", "wed-invite-result", "wed-photo-result", "wed-music-result"].forEach(
      (id) => {
        const node = $(id);
        if (node) node.hidden = true;
      }
    );
    ["wed-plan-error", "wed-invite-error", "wed-photo-error", "wed-music-error", "wed-guests-error"].forEach(
      (id) => showError(id, "")
    );
    const log = $("wed-chat-log");
    if (log) log.innerHTML = "";
    if ($("wed-chat-sources")) $("wed-chat-sources").hidden = true;
    guests = [];
  }

  async function onOpen() {
    resetView();
    try {
      await loadConfig();
      await refreshPlans();
      const g = await api.guests();
      setGuests(g);
    } catch (err) {
      showError("wed-plan-error", `could not load Wedding: ${err.message}`);
    }
  }

  function init() {
    if (initialized) return;
    initialized = true;
    wireTabs();
    wirePlan();
    wirePlanActions();
    wireChat();
    wireGuests();
    wireInvite();
    wirePhotos();
    wireMusic();
  }

  document.addEventListener("atelier:switch", (e) => {
    if (e.detail && e.detail.module === "wedding") {
      init();
      onOpen();
    }
  });

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.wedding = { onOpen };
})(window);
