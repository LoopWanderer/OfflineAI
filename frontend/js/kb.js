/*
 * kb.js -- the Knowledge Base management page (Task 0.11).
 *
 * Drives frontend/pages/knowledge_base.html against the existing /api/kb/*
 * routes (backend/knowledge_base/kb_service.py, §8.5/§8.6 of
 * 01_PROJECT_DESIGN.md):
 *
 *   POST   /api/kb/add            multipart upload (field "file") -> queued
 *   GET    /api/kb/status/{id}    poll ingestion progress (0.0 -> 1.0)
 *   GET    /api/kb/list           the managed item list + stats
 *   DELETE /api/kb/{id}           remove one item (index + original)
 *   POST   /api/kb/clear          empty the whole store
 *   GET    /api/kb/file/{id}      open-in-tab / download the original
 *
 * Upload is async on the backend: POST /api/kb/add stages the file and
 * returns immediately with a `queued` record; the heavy parse/caption/
 * transcribe/embed work runs in a background pool. So each item shows a
 * per-item progress indicator polled from /api/kb/status/{doc_id} until it
 * reaches `complete` (or `error`) -- a video visibly advances through
 * "captioning keyframes" and "transcribing audio".
 *
 * Plain JS, no framework, no build step, no CDN. Every /api/kb/* call and
 * the DOM wiring live here so this page's behavior is in exactly one file.
 */

(function (global) {
  "use strict";

  // Poll interval for an in-flight item's /api/kb/status/{id} (ms). Snappy
  // enough that captioning/transcription stages are visible without hammering
  // the single-user local backend.
  const STATUS_POLL_MS = 700;

  // Terminal ingestion states -- once here, stop polling.
  const TERMINAL_STATES = new Set(["complete", "error", "stopped"]);

  // media_type (document-level, from the manifest) -> a small emoji + label.
  const MEDIA_META = {
    text: { icon: "\u{1F4C4}", label: "Document" },
    document: { icon: "\u{1F4C4}", label: "Document" },
    image: { icon: "\u{1F5BC}\u{FE0F}", label: "Image" },
    video: { icon: "\u{1F3AC}", label: "Video" },
    audio: { icon: "\u{1F3A7}", label: "Audio" },
  };

  // ---------------------------------------------------------------------
  // Small fetch helpers (mirror api.js's error convention: surface the
  // FastAPI `detail` when present).
  // ---------------------------------------------------------------------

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
      const method = (options && options.method) || "GET";
      const error = new Error(`${method} ${path} failed: ${response.status} ${detail}`);
      error.status = response.status;
      error.detail = detail;
      throw error;
    }
    if (response.status === 204) {
      return null;
    }
    return response.json();
  }

  const kbApi = {
    /** GET /api/kb/list -> {documents: [...], stats: {...}}. */
    list() {
      return requestJSON("/api/kb/list");
    },
    /** POST /api/kb/add (multipart) -> {status, document}. */
    add(file) {
      const form = new FormData();
      // The route parameter is `file: UploadFile = File(...)`.
      form.append("file", file, file.name);
      return requestJSON("/api/kb/add", { method: "POST", body: form });
    },
    /** GET /api/kb/status/{id} -> {state, stage, progress, ...}. */
    status(docId) {
      return requestJSON(`/api/kb/status/${encodeURIComponent(docId)}`);
    },
    /** DELETE /api/kb/{id} -> {status, doc_id}. */
    remove(docId) {
      return requestJSON(`/api/kb/${encodeURIComponent(docId)}`, { method: "DELETE" });
    },
    /** POST /api/kb/clear -> {status, removed}. */
    clear() {
      return requestJSON("/api/kb/clear", { method: "POST" });
    },
  };

  // ---------------------------------------------------------------------
  // Formatting helpers
  // ---------------------------------------------------------------------

  function formatBytes(bytes) {
    if (bytes === null || bytes === undefined) {
      return "";
    }
    if (bytes < 1024) {
      return `${bytes} B`;
    }
    const units = ["KB", "MB", "GB", "TB"];
    let value = bytes / 1024;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
  }

  function mediaMeta(mediaType) {
    return MEDIA_META[mediaType] || { icon: "\u{1F4CE}", label: "File" };
  }

  function extLabel(filename) {
    const dot = filename.lastIndexOf(".");
    if (dot === -1 || dot === filename.length - 1) {
      return "";
    }
    return filename.slice(dot + 1).toUpperCase();
  }

  function pct(progress) {
    const value = Math.max(0, Math.min(1, Number(progress) || 0));
    return Math.round(value * 100);
  }

  // ---------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------

  // The server's per-file limit, from GET /api/kb/list (0 = not known yet).
  let maxUploadBytes = 0;

  // doc_id -> the public list record (name/type/size/status/url/openable).
  const docs = new Map();
  // doc_id -> the latest /api/kb/status/{id} object (live stage + progress).
  const liveStatus = new Map();
  // doc_id -> the running poll timer, so we never double-poll.
  const pollTimers = new Map();
  // doc_id -> the rendered row element, for in-place status updates.
  const rows = new Map();

  // DOM handles (assigned in init()).
  let dropzone;
  let fileInput;
  let listEl;
  let emptyEl;
  let statsEl;
  let clearBtn;
  let messageEl;

  let messageTimer = null;

  // ---------------------------------------------------------------------
  // Messages (transient, non-blocking)
  // ---------------------------------------------------------------------

  function showMessage(text, isError) {
    if (!messageEl) {
      return;
    }
    messageEl.textContent = text;
    messageEl.hidden = false;
    messageEl.classList.toggle("kb-message-error", Boolean(isError));
    if (messageTimer) {
      clearTimeout(messageTimer);
    }
    messageTimer = setTimeout(() => {
      messageEl.hidden = true;
    }, 6000);
  }

  // ---------------------------------------------------------------------
  // Row rendering
  // ---------------------------------------------------------------------

  function statusOf(doc) {
    // Prefer the live progress record (has the stage + fine-grained
    // progress); fall back to the manifest record's terminal status.
    const live = liveStatus.get(doc.doc_id);
    if (live) {
      return live;
    }
    return {
      state: doc.status || "complete",
      stage: doc.status || "complete",
      progress: doc.status === "complete" ? 1.0 : 0.0,
      detail: "",
      num_chunks: doc.num_chunks || 0,
      error: null,
    };
  }

  function buildStatusCell(doc) {
    const cell = document.createElement("div");
    cell.className = "kb-item-status";
    const status = statusOf(doc);
    const state = status.state;

    if (state === "complete") {
      const badge = document.createElement("span");
      badge.className = "kb-badge kb-badge-complete";
      const chunks = status.num_chunks || doc.num_chunks || 0;
      badge.textContent = chunks ? `Ready · ${chunks} chunk${chunks === 1 ? "" : "s"}` : "Ready";
      cell.appendChild(badge);
      if (doc.note) {
        const note = document.createElement("span");
        note.className = "kb-note";
        note.textContent = doc.note;
        cell.appendChild(note);
      }
    } else if (state === "error") {
      const badge = document.createElement("span");
      badge.className = "kb-badge kb-badge-error";
      badge.textContent = "Failed";
      if (status.error) {
        badge.title = status.error;
      }
      cell.appendChild(badge);
    } else if (state === "stopped") {
      const badge = document.createElement("span");
      badge.className = "kb-badge";
      badge.textContent = "Stopped";
      const note = document.createElement("span");
      note.className = "kb-note";
      note.textContent = status.error || doc.note || "";
      cell.append(badge, note);
    } else {
      // queued / processing -> a progress bar + a stage label.
      const percent = pct(status.progress);
      const bar = document.createElement("div");
      bar.className = "kb-progress";
      const fill = document.createElement("div");
      fill.className = "kb-progress-fill";
      fill.style.width = `${percent}%`;
      bar.appendChild(fill);

      const label = document.createElement("span");
      label.className = "kb-status-label";
      const stage = status.stage && status.stage !== state ? status.stage : state;
      const detail = status.detail ? ` (${status.detail})` : "";
      label.textContent = `${stage}${detail} · ${percent}%`;

      cell.append(bar, label);
    }
    return cell;
  }

  function buildRow(doc) {
    const row = document.createElement("div");
    row.className = "kb-item";
    row.dataset.docId = doc.doc_id;

    // --- name + meta -----------------------------------------------------
    const main = document.createElement("div");
    main.className = "kb-item-main";

    const meta = mediaMeta(doc.media_type);
    const name = document.createElement("div");
    name.className = "kb-item-name";
    name.title = doc.original_filename || doc.filename || "";
    const icon = document.createElement("span");
    icon.className = "kb-item-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = meta.icon;
    const nameText = document.createElement("span");
    nameText.className = "kb-item-name-text";
    nameText.textContent = doc.original_filename || doc.filename || doc.doc_id;
    name.append(icon, nameText);

    const sub = document.createElement("div");
    sub.className = "kb-item-meta";
    const ext = extLabel(doc.original_filename || doc.filename || "");
    const typeLabel = ext ? `${meta.label} · ${ext}` : meta.label;
    const size = formatBytes(doc.size_bytes);
    sub.textContent = size ? `${typeLabel} · ${size}` : typeLabel;

    main.append(name, sub);

    // --- status ----------------------------------------------------------
    const statusCell = buildStatusCell(doc);

    // --- actions ---------------------------------------------------------
    const actions = document.createElement("div");
    actions.className = "kb-item-actions";

    // "Open" for browser-renderable types (new tab); "Download" otherwise
    // (the backend sets Content-Disposition: attachment for those, e.g.
    // docx). doc.openable_in_tab comes straight from the manifest record.
    const open = document.createElement("a");
    open.className = "kb-btn kb-btn-open";
    open.href = doc.url || `/api/kb/file/${encodeURIComponent(doc.doc_id)}`;
    if (doc.openable_in_tab) {
      open.textContent = "Open";
      open.target = "_blank";
      open.rel = "noopener";
    } else {
      open.textContent = "Download";
      open.setAttribute("download", doc.original_filename || doc.filename || "");
    }

    const del = document.createElement("button");
    del.type = "button";
    del.className = "kb-btn kb-btn-delete";
    del.textContent = "Delete";
    del.addEventListener("click", () => onDelete(doc));

    // Beside the progress bar. Not inside the status cell: that is rebuilt every second,
    // which would lose a click.
    if (!TERMINAL_STATES.has(statusOf(doc).state)) {
      const cancel = global.OfflineAI.cancelButton(doc.doc_id);
      cancel.classList.add("kb-btn");
      actions.append(cancel);
    }
    actions.append(open, del);

    row.append(main, statusCell, actions);
    return row;
  }

  function upsertRow(doc) {
    docs.set(doc.doc_id, doc);
    const existing = rows.get(doc.doc_id);
    const fresh = buildRow(doc);
    if (existing) {
      existing.replaceWith(fresh);
    } else {
      listEl.appendChild(fresh);
    }
    rows.set(doc.doc_id, fresh);
  }

  function updateRowStatus(docId) {
    // In-place refresh of just one row's status cell during polling, so we
    // don't rebuild (and steal focus from) the action buttons every tick.
    const row = rows.get(docId);
    const doc = docs.get(docId);
    if (!row || !doc) {
      return;
    }
    const oldCell = row.querySelector(".kb-item-status");
    const newCell = buildStatusCell(doc);
    if (oldCell) {
      oldCell.replaceWith(newCell);
    }
  }

  function removeRow(docId) {
    const row = rows.get(docId);
    if (row) {
      row.remove();
    }
    rows.delete(docId);
    docs.delete(docId);
    liveStatus.delete(docId);
    stopPolling(docId);
  }

  function updateChrome() {
    const count = docs.size;
    emptyEl.hidden = count > 0;
    listEl.hidden = count === 0;
    clearBtn.disabled = count === 0;
    if (count === 0) {
      statsEl.innerHTML = "&nbsp;";
    } else {
      statsEl.textContent = `${count} item${count === 1 ? "" : "s"}`;
    }
  }

  // ---------------------------------------------------------------------
  // List sync (authoritative rebuild from GET /api/kb/list)
  // ---------------------------------------------------------------------

  async function refreshList() {
    let payload;
    try {
      payload = await kbApi.list();
    } catch (err) {
      console.error("kb: failed to load /api/kb/list", err);
      showMessage("Could not load the Knowledge Base list.", true);
      return;
    }
    maxUploadBytes = payload.max_upload_bytes || 0;
    const documents = payload.documents || [];
    const seen = new Set();

    for (const doc of documents) {
      seen.add(doc.doc_id);
      upsertRow(doc);
      // Anything not yet finished needs its progress polled.
      if (!TERMINAL_STATES.has(doc.status)) {
        startPolling(doc.doc_id);
      }
    }
    // Drop rows for documents that no longer exist server-side (e.g. wiped
    // by another tab or a restart).
    for (const docId of Array.from(rows.keys())) {
      if (!seen.has(docId)) {
        removeRow(docId);
      }
    }
    updateChrome();
  }

  // ---------------------------------------------------------------------
  // Per-item status polling
  // ---------------------------------------------------------------------

  function startPolling(docId) {
    if (pollTimers.has(docId)) {
      return;
    }
    // Kick an immediate poll, then keep going on the interval.
    pollOnce(docId);
    const timer = setInterval(() => pollOnce(docId), STATUS_POLL_MS);
    pollTimers.set(docId, timer);
  }

  function stopPolling(docId) {
    const timer = pollTimers.get(docId);
    if (timer) {
      clearInterval(timer);
      pollTimers.delete(docId);
    }
  }

  async function pollOnce(docId) {
    let status;
    try {
      status = await kbApi.status(docId);
    } catch (err) {
      if (err.status === 404) {
        // The item is gone (deleted / cleared / wiped) -- stop chasing it.
        removeRow(docId);
        updateChrome();
      } else {
        console.error(`kb: status poll failed for ${docId}`, err);
      }
      return;
    }
    liveStatus.set(docId, status);
    updateRowStatus(docId);

    if (TERMINAL_STATES.has(status.state)) {
      stopPolling(docId);
      // Pull the authoritative record (final chunk count, media type, and
      // the correct Open/Download disposition) once ingestion settles.
      refreshList();
    }
  }

  // ---------------------------------------------------------------------
  // Upload
  // ---------------------------------------------------------------------

  function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) {
      return;
    }
    files.forEach(uploadOne);
  }

  async function uploadOne(file) {
    // Checked here too, so a large file is refused before it is sent (KI-033).
    if (maxUploadBytes && file.size > maxUploadBytes) {
      showMessage(
        `"${file.name}" is too large (${formatBytes(file.size)}): the limit is ` +
        `${formatBytes(maxUploadBytes)} per file.`, true
      );
      return;
    }
    let result;
    try {
      result = await kbApi.add(file);
    } catch (err) {
      console.error("kb: upload failed", file.name, err);
      if (err.status === 415) {
        showMessage(`"${file.name}" is not a supported file type.`, true);
      } else {
        showMessage(`Upload of "${file.name}" failed: ${err.detail || err.message}`, true);
      }
      return;
    }
    const doc = result.document;
    upsertRow(doc);
    updateChrome();
    // Kick off progress polling immediately; the file may already be
    // `queued` and will advance through processing to complete.
    startPolling(doc.doc_id);
  }

  // ---------------------------------------------------------------------
  // Delete / clear
  // ---------------------------------------------------------------------

  async function onDelete(doc) {
    const label = doc.original_filename || doc.filename || "this item";
    if (!global.confirm(`Delete "${label}" from the Knowledge Base?`)) {
      return;
    }
    try {
      await kbApi.remove(doc.doc_id);
    } catch (err) {
      if (err.status !== 404) {
        console.error("kb: delete failed", doc.doc_id, err);
        showMessage(err.status === 409 ? err.detail : `Could not delete "${label}".`, true);
        refreshList();
        return;
      }
      // 404 == already gone; fall through to remove the row locally.
    }
    removeRow(doc.doc_id);
    updateChrome();
  }

  async function onClear() {
    if (!docs.size) {
      return;
    }
    if (!global.confirm(
      "Clear the entire Knowledge Base? This permanently removes every " +
      "item and cannot be undone."
    )) {
      return;
    }
    clearBtn.disabled = true;
    try {
      await kbApi.clear();
    } catch (err) {
      console.error("kb: clear failed", err);
      showMessage(err.status === 409 ? err.detail : "Could not clear the Knowledge Base.", true);
      refreshList();
      clearBtn.disabled = false;
      return;
    }
    // Tear down every row + poller locally, then reconcile with the server.
    for (const docId of Array.from(rows.keys())) {
      removeRow(docId);
    }
    updateChrome();
    refreshList();
  }

  // ---------------------------------------------------------------------
  // Dropzone / picker wiring
  // ---------------------------------------------------------------------

  function preventDefaults(event) {
    event.preventDefault();
    event.stopPropagation();
  }

  function wireDropzone() {
    // Clicking / keyboard-activating the zone opens the file picker.
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", () => {
      handleFiles(fileInput.files);
      // Reset so selecting the same file again re-fires `change`.
      fileInput.value = "";
    });

    ["dragenter", "dragover"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        preventDefaults(event);
        dropzone.classList.add("kb-dropzone-active");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        preventDefaults(event);
        dropzone.classList.remove("kb-dropzone-active");
      });
    });
    dropzone.addEventListener("drop", (event) => {
      const dt = event.dataTransfer;
      if (dt && dt.files) {
        handleFiles(dt.files);
      }
    });

    // Stop a file dropped anywhere ELSE on the page from navigating the tab
    // away (the browser default for a dropped file).
    ["dragover", "drop"].forEach((name) => {
      global.addEventListener(name, (event) => {
        if (!dropzone.contains(event.target)) {
          preventDefaults(event);
        }
      });
    });
  }

  // ---------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------

  function init() {
    dropzone = document.getElementById("kb-dropzone");
    fileInput = document.getElementById("kb-file-input");
    listEl = document.getElementById("kb-list");
    emptyEl = document.getElementById("kb-empty");
    statsEl = document.getElementById("kb-stats");
    clearBtn = document.getElementById("kb-clear-btn");
    messageEl = document.getElementById("kb-message");

    if (!dropzone || !fileInput || !listEl) {
      return;
    }

    wireDropzone();
    clearBtn.addEventListener("click", onClear);

    updateChrome();
    refreshList();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  // Expose the API wrapper for reuse / debugging (mirrors the OfflineAI
  // namespace convention). The page wiring above is self-contained.
  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.kbApi = kbApi;
})(window);
