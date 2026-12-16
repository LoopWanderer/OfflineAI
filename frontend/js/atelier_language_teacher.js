/*
 * atelier_language_teacher.js -- the Language Teacher sub-module view (Task 6.2).
 *
 * Drives the #view-language_teacher section of frontend/pages/atelier.html
 * against backend/products/atelier/language_teacher/service.py:
 *
 *   GET  /api/atelier/language_teacher/config           languages/levels/note
 *   GET  /api/atelier/language_teacher/courses          session course list
 *   POST /api/atelier/language_teacher/author           author -> job id
 *   GET  /api/atelier/language_teacher/course/{id}       full course
 *   DELETE .../course/{id}                               drop a course
 *   GET  .../course/{id}/export                          download JSON
 *   POST /api/atelier/language_teacher/import            import course JSON
 *   POST /api/atelier/language_teacher/lesson_media      flashcards+audio -> job id
 *   POST /api/atelier/language_teacher/speaking          transcribe + word feedback
 *   GET  /api/atelier/language_teacher/job/{id}          poll author + media jobs
 *
 * Each Atelier sub-module is its OWN product-scope; switching away wipes this
 * one's session server-side (atelier.js -> POST /api/atelier/switch), so this
 * view reloads its (now empty) course list on the "atelier:switch" event.
 *
 * Exercise check-answer logic runs CLIENT-SIDE here (§7.2). Plain JS, no
 * framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  const BASE = "/api/atelier/language_teacher";
  const POLL_INTERVAL_MS = 500;

  // The most errors of a list shown in one message; the rest are counted.
  const MAX_DETAIL_ERRORS = 5;

  // A readable message from an error response's `detail` (KI-141): a string
  // as it is; the import's {message, errors} object as the message and the
  // first few errors; FastAPI's validation list as its first few `msg`s.
  function describeDetail(detail, fallback) {
    if (typeof detail === "string" && detail) return detail;
    const listed = (items, format) => {
      const shown = items.slice(0, MAX_DETAIL_ERRORS).map(format).join("; ");
      const more = items.length - MAX_DETAIL_ERRORS;
      return more > 0 ? `${shown}; and ${more} more` : shown;
    };
    if (Array.isArray(detail) && detail.length) {
      return listed(detail, (e) => (e && e.msg ? e.msg : String(e)));
    }
    if (detail && typeof detail === "object") {
      const message = typeof detail.message === "string" && detail.message ? detail.message : fallback;
      const errors = Array.isArray(detail.errors) ? detail.errors : [];
      return errors.length ? `${message}: ${listed(errors, String)}` : message;
    }
    return fallback;
  }

  async function requestJSON(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = describeDetail(body.detail, detail);
      } catch (err) {
        /* keep statusText */
      }
      throw new Error(detail);
    }
    return response.json();
  }

  const api = {
    config: () => requestJSON(`${BASE}/config`),
    courses: () => requestJSON(`${BASE}/courses`),
    course: (id) => requestJSON(`${BASE}/course/${encodeURIComponent(id)}`),
    deleteCourse: (id) =>
      requestJSON(`${BASE}/course/${encodeURIComponent(id)}`, { method: "DELETE" }),
    exportCourse: (id) => requestJSON(`${BASE}/course/${encodeURIComponent(id)}/export`),
    author: (body) =>
      requestJSON(`${BASE}/author`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    importCourse: (course) =>
      requestJSON(`${BASE}/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ course }),
      }),
    lessonMedia: (body) =>
      requestJSON(`${BASE}/lesson_media`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    speaking: (body) =>
      requestJSON(`${BASE}/speaking`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    job: (id) => requestJSON(`${BASE}/job/${encodeURIComponent(id)}`),
  };

  // ---- state -------------------------------------------------------------
  let cfg = null; // {languages, levels, pronunciation_note}
  let openCourse = null; // the full course dict currently open
  let currentLesson = { unit: 0, lesson: 0 };
  let lessonMedia = null; // {flashcards, audio, sound_missing, unfinished} for the open lesson
  let recorder = null;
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

  // Mirror of backend lesson_render.normalize_answer (client-side check).
  const _PUNCT = " \t\r\n.,!?;:¿¡\"'()[]{}«».！？、";
  function normalizeAnswer(text) {
    if (!text) return "";
    let n = text.normalize("NFC").trim().toLowerCase();
    n = n.split(/\s+/).join(" ");
    let start = 0;
    let end = n.length;
    while (start < end && _PUNCT.indexOf(n[start]) !== -1) start++;
    while (end > start && _PUNCT.indexOf(n[end - 1]) !== -1) end--;
    return n.slice(start, end);
  }

  // ---- job polling -------------------------------------------------------
  function pollJob(jobId, { fillId, phaseId, progressId }, onDone, onError) {
    const fillEl = fillId ? $(fillId) : null;
    const phaseEl = phaseId ? $(phaseId) : null;
    const progressEl = progressId ? $(progressId) : null;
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
          else if (job.status === "error") finish(() => onError(job.error || "the job failed", job));
          else setTimeout(tick, POLL_INTERVAL_MS);
        })
        .catch((err) => finish(() => onError(err.message)));
    }
    tick();
  }

  /** A job someone stopped didn't fail (KI-249): its sentence stands alone. */
  function endedWith(what, message) {
    return message.startsWith("Stopped") ? message : `${what} failed: ${message}`;
  }

  // =======================================================================
  // Home view: author form + course library
  // =======================================================================

  async function loadConfig() {
    if (cfg) return cfg;
    cfg = await api.config();
    const langSel = $("lt-language");
    const levelSel = $("lt-level");
    if (langSel && !langSel.options.length) {
      cfg.languages.forEach((l) => {
        const opt = el("option", null, `${l.name} (${l.code})`);
        opt.value = l.code;
        langSel.appendChild(opt);
      });
      langSel.value = "es"; // the manual-test default (Spanish A1)
    }
    if (levelSel && !levelSel.options.length) {
      cfg.levels.forEach((lv) => {
        const opt = el("option", null, lv);
        opt.value = lv;
        levelSel.appendChild(opt);
      });
    }
    const note = $("lt-pronunciation-note");
    if (note && cfg.pronunciation_note) note.textContent = cfg.pronunciation_note;
    return cfg;
  }

  async function refreshCourses() {
    let data;
    try {
      data = await api.courses();
    } catch (err) {
      return; // sub-module not open yet / wiped
    }
    const list = $("lt-course-list");
    const empty = $("lt-courses-empty");
    if (!list) return;
    list.innerHTML = "";
    const courses = data.courses || [];
    if (empty) empty.hidden = courses.length > 0;
    courses.forEach((c) => list.appendChild(courseRow(c)));
  }

  function courseRow(summary) {
    const li = el("li", "lt-course-row");
    const info = el("div", "lt-course-info");
    info.appendChild(el("strong", null, summary.title || "Untitled course"));
    info.appendChild(
      el(
        "span",
        "lt-course-meta",
        `${summary.language_name} · ${summary.level} · ${summary.lesson_count} lesson(s) · ${summary.focus}`
      )
    );
    const actions = el("div", "lt-course-actions");
    const openBtn = el("button", "hub-primary", "Open");
    openBtn.type = "button";
    openBtn.addEventListener("click", () => openCourseById(summary.id));
    const exportBtn = el("button", "hub-secondary", "Export");
    exportBtn.type = "button";
    exportBtn.addEventListener("click", () => exportCourse(summary.id));
    const delBtn = el("button", "hub-secondary", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => {
      api.deleteCourse(summary.id).then(refreshCourses).catch(() => {});
    });
    actions.appendChild(openBtn);
    actions.appendChild(exportBtn);
    actions.appendChild(delBtn);
    li.appendChild(info);
    li.appendChild(actions);
    return li;
  }

  async function exportCourse(id, errorId = "lt-author-error") {
    try {
      const out = await api.exportCourse(id);
      const a = document.createElement("a");
      a.href = out.data_url;
      a.download = out.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      showError(errorId, "Export failed: " + err.message);
    }
  }

  function wireAuthorForm() {
    const form = $("lt-author-form");
    if (!form) return;
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      showError("lt-author-error", null);
      const language = $("lt-language").value;
      const level = $("lt-level").value;
      const focus = $("lt-focus").value.trim();
      if (!focus) {
        showError("lt-author-error", "Please enter a focus for the course.");
        return;
      }
      const btn = $("lt-author-btn");
      btn.disabled = true;
      api
        .author({ language, level, focus })
        .then((job) => {
          pollJob(
            job.id,
            { fillId: "lt-author-fill", phaseId: "lt-author-phase", progressId: "lt-author-progress" },
            (done) => {
              btn.disabled = false;
              refreshCourses();
              const course = done.result && done.result.course;
              if (course) openCourse = course, renderOpenCourse(course);
            },
            (message) => {
              btn.disabled = false;
              showError("lt-author-error", endedWith("Authoring", message));
            }
          );
        })
        .catch((err) => {
          btn.disabled = false;
          showError("lt-author-error", err.message);
        });
    });
  }

  function wireImport() {
    const input = $("lt-import-input");
    if (!input) return;
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        let parsed;
        try {
          parsed = JSON.parse(reader.result);
        } catch (err) {
          showError("lt-author-error", "That file is not valid JSON.");
          return;
        }
        api
          .importCourse(parsed)
          .then(() => {
            showError("lt-author-error", null);
            refreshCourses();
          })
          .catch((err) => showError("lt-author-error", "Import failed: " + err.message));
      };
      reader.readAsText(file);
      input.value = "";
    });
  }

  // =======================================================================
  // Course view: lessons, flashcards, audio, exercises, speaking
  // =======================================================================

  async function openCourseById(id) {
    try {
      openCourse = await api.course(id);
    } catch (err) {
      showError("lt-author-error", "Could not open course: " + err.message);
      return;
    }
    renderOpenCourse(openCourse);
  }

  function lessonOptions(course) {
    const opts = [];
    (course.units || []).forEach((unit, ui) => {
      (unit.lessons || []).forEach((lesson, li) => {
        opts.push({ ui, li, label: `${unit.title} — ${lesson.title}` });
      });
    });
    return opts;
  }

  function renderOpenCourse(course) {
    $("lt-home").hidden = true;
    $("lt-course-view").hidden = false;
    $("lt-course-title").textContent = course.title || "Course";
    $("lt-course-description").textContent = course.description || "";

    const sel = $("lt-lesson-select");
    sel.innerHTML = "";
    lessonOptions(course).forEach((o, idx) => {
      const opt = el("option", null, o.label);
      opt.value = String(idx);
      opt.dataset.ui = String(o.ui);
      opt.dataset.li = String(o.li);
      sel.appendChild(opt);
    });
    sel.onchange = () => {
      const opt = sel.options[sel.selectedIndex];
      currentLesson = { unit: Number(opt.dataset.ui), lesson: Number(opt.dataset.li) };
      openLesson();
    };
    if (sel.options.length) {
      const opt = sel.options[0];
      currentLesson = { unit: Number(opt.dataset.ui), lesson: Number(opt.dataset.li) };
    }
    openLesson();
  }

  /** Show the chosen lesson from the start: nothing of the one before stays. The same
   *  lesson drawn again, once its cards are ready, keeps the sentence and the recording
   *  (`renderLesson`). */
  function openLesson() {
    lessonMedia = null;
    showError("lt-lesson-error", null);
    showError("lt-speaking-error", null);
    renderLesson();
    populateSpeakingTargets(currentLessonObj());
    resetRecorder();
    ensureRecorder(); // its Record button; the microphone waits for a click on it
  }

  function currentLessonObj() {
    try {
      return openCourse.units[currentLesson.unit].lessons[currentLesson.lesson];
    } catch (err) {
      return null;
    }
  }

  function audioById(id) {
    if (!lessonMedia) return null;
    return (lessonMedia.audio || []).find((a) => a.id === id) || null;
  }
  function flashcardForItem(itemIndex) {
    if (!lessonMedia) return null;
    return (lessonMedia.flashcards || []).find((f) => f.item_index === itemIndex) || null;
  }

  function playButton(dataUrl) {
    const btn = el("button", "hub-secondary lt-play", "▶");
    btn.type = "button";
    btn.title = "Play audio";
    btn.disabled = !dataUrl;
    if (dataUrl) {
      btn.addEventListener("click", () => {
        const audio = new Audio(dataUrl);
        audio.play().catch(() => {});
      });
    }
    return btn;
  }

  function renderLesson() {
    const body = $("lt-lesson-body");
    if (!body) return;
    body.innerHTML = "";
    const lesson = currentLessonObj();
    if (!lesson) return;

    // A "Prepare lesson media" button (lazy flashcards + audio).
    const mediaBar = el("div", "lt-form-actions");
    const noSound = Boolean(lessonMedia && lessonMedia.sound_missing);
    const unfinished = Boolean(lessonMedia && lessonMedia.unfinished); // it was cancelled, or failed
    const prepBtn = el(
      "button",
      "hub-primary",
      noSound
        ? "Try the sound again"
        : unfinished
        ? "Make the missing flashcards & audio"
        : lessonMedia
        ? "Regenerate flashcards & audio"
        : "Prepare flashcards & audio"
    );
    prepBtn.type = "button";
    // Without `force`, the server keeps what it has and makes only the rest.
    prepBtn.addEventListener("click", () => prepareMedia(Boolean(lessonMedia) && !noSound && !unfinished));
    mediaBar.appendChild(prepBtn);
    body.appendChild(mediaBar);

    (lesson.items || []).forEach((item, ii) => {
      body.appendChild(renderItem(item, ii));
    });
  }

  function renderItem(item, ii) {
    const card = el("div", `lt-item lt-item-${item.type}`);
    if (item.type === "vocab") {
      const head = el("div", "lt-vocab-head");
      const term = el("span", "lt-term", item.term);
      head.appendChild(term);
      const audio = audioById(`i${ii}:term`);
      head.appendChild(playButton(audio ? audio.data_url : null));
      head.appendChild(el("span", "lt-translation", "— " + (item.translation || "")));
      if (item.part_of_speech) head.appendChild(el("em", "lt-pos", " (" + item.part_of_speech + ")"));
      card.appendChild(head);
      if (item.example) {
        const ex = el("div", "lt-vocab-example");
        ex.appendChild(el("span", null, item.example));
        const exAudio = audioById(`i${ii}:example`);
        ex.appendChild(playButton(exAudio ? exAudio.data_url : null));
        card.appendChild(ex);
      }
      const card_ = flashcardForItem(ii);
      if (card_) {
        const img = document.createElement("img");
        img.className = "lt-flashcard";
        img.src = card_.data_url;
        img.alt = "Flashcard for " + item.term;
        card.appendChild(img);
      }
    } else if (item.type === "example") {
      const row = el("div", "lt-example-row");
      row.appendChild(el("span", "lt-example-text", item.text));
      const audio = audioById(`i${ii}:text`);
      row.appendChild(playButton(audio ? audio.data_url : null));
      card.appendChild(row);
      card.appendChild(el("span", "lt-translation", item.translation || ""));
    } else if (item.type === "grammar") {
      card.appendChild(el("strong", "lt-grammar-title", item.title));
      card.appendChild(el("p", "lt-grammar-explanation", item.explanation));
    } else if (item.type === "exercise") {
      card.appendChild(renderExercise(item));
    }
    return card;
  }

  function renderExercise(item) {
    const wrap = el("div", "lt-exercise");
    // What to do and, for a gap, what the sentence means. Older exported courses have neither.
    if (item.instruction) wrap.appendChild(el("p", "studio-note", item.instruction));
    wrap.appendChild(el("p", "lt-exercise-q", item.question));
    if (item.hint) wrap.appendChild(el("p", "lt-translation", `— ${item.hint}`));
    const feedback = el("span", "lt-exercise-feedback");

    if (item.exercise_type === "multiple_choice" && Array.isArray(item.choices)) {
      const choices = el("div", "lt-choices");
      item.choices.forEach((choice) => {
        const btn = el("button", "hub-secondary", choice);
        btn.type = "button";
        btn.addEventListener("click", () => {
          const ok = normalizeAnswer(choice) === normalizeAnswer(item.answer);
          feedback.textContent = ok ? "✓ Correct" : "✗ Try again";
          feedback.className = "lt-exercise-feedback " + (ok ? "is-ok" : "is-bad");
        });
        choices.appendChild(btn);
      });
      wrap.appendChild(choices);
    } else {
      const input = el("input", "lt-exercise-input");
      input.type = "text";
      input.placeholder = "Your answer";
      const check = el("button", "hub-secondary", "Check");
      check.type = "button";
      check.addEventListener("click", () => {
        const ok = normalizeAnswer(input.value) === normalizeAnswer(item.answer);
        feedback.textContent = ok ? "✓ Correct" : "✗ Not quite";
        feedback.className = "lt-exercise-feedback " + (ok ? "is-ok" : "is-bad");
      });
      const row = el("div", "lt-form-actions");
      row.appendChild(input);
      row.appendChild(check);
      wrap.appendChild(row);
    }
    wrap.appendChild(feedback);
    return wrap;
  }

  function prepareMedia(force) {
    const lesson = currentLessonObj();
    showError("lt-lesson-error", null);
    api
      .lessonMedia({
        course_id: openCourse.id,
        unit_index: currentLesson.unit,
        lesson_index: currentLesson.lesson,
        force: Boolean(force),
      })
      .then((job) => {
        pollJob(
          job.id,
          { fillId: "lt-media-fill", phaseId: "lt-media-phase", progressId: "lt-media-progress" },
          (done) => {
            // Another lesson may be open by now; this one's cards aren't for it (KI-206).
            if (currentLessonObj() !== lesson) return;
            lessonMedia = done.result || { flashcards: [], audio: [] };
            renderLesson();
            showError("lt-lesson-error", lessonMedia.sound_missing);
          },
          (message, job) => {
            // What was finished by then stays (KI-249).
            if (job && job.result && currentLessonObj() === lesson) {
              lessonMedia = job.result;
              renderLesson();
            }
            showError("lt-lesson-error", endedWith("Media generation", message));
          }
        );
      })
      .catch((err) => showError("lt-lesson-error", err.message));
  }

  // ---- speaking practice -------------------------------------------------

  function foreignTargets(lesson) {
    const out = [];
    (lesson.items || []).forEach((item) => {
      if (item.type === "vocab") {
        if (item.term) out.push(item.term);
        if (item.example) out.push(item.example);
      } else if (item.type === "example" && item.text) {
        out.push(item.text);
      }
    });
    return out;
  }

  function populateSpeakingTargets(lesson) {
    const sel = $("lt-speaking-target");
    if (!sel) return;
    sel.innerHTML = "";
    foreignTargets(lesson || {}).forEach((text) => {
      const opt = el("option", null, text);
      opt.value = text;
      sel.appendChild(opt);
    });
    const result = $("lt-speaking-result");
    if (result) result.hidden = true;
  }

  function ensureRecorder() {
    if (recorder) return recorder;
    if (!global.OfflineAI || !global.OfflineAI.createAudioRecorder) return null;
    recorder = global.OfflineAI.createAudioRecorder({
      container: "lt-recorder",
      maxSeconds: 20,
      hint: "Record yourself saying the target sentence, then check.",
    });
    return recorder;
  }

  /** Drop the recording and close the microphone, also while one is being made. */
  function resetRecorder() {
    if (recorder) recorder.reset();
  }

  function wireSpeaking() {
    const btn = $("lt-speaking-check");
    if (!btn) return;
    btn.addEventListener("click", () => {
      showError("lt-speaking-error", null);
      const sel = $("lt-speaking-target");
      const target = sel && sel.value;
      if (!target) {
        showError("lt-speaking-error", "Pick a target sentence first.");
        return;
      }
      const rec = ensureRecorder();
      const clip = rec && rec.getClip();
      if (!clip) {
        showError("lt-speaking-error", "Record yourself first, then check.");
        return;
      }
      btn.disabled = true;
      $("lt-speaking-result").hidden = true; // the last attempt's
      api
        .speaking({ target, language: openCourse.language, audio: clip.dataUrl, course_id: openCourse.id })
        .then((res) => {
          btn.disabled = false;
          renderSpeakingResult(res);
        })
        .catch((err) => {
          btn.disabled = false;
          showError("lt-speaking-error", err.message);
        });
    });
  }

  function renderSpeakingResult(res) {
    const result = $("lt-speaking-result");
    if (!result) return;
    result.hidden = false;
    $("lt-speaking-score").textContent = `Match: ${res.score}% (${res.matched}/${res.total} words)`;
    const words = $("lt-speaking-words");
    words.innerHTML = "";
    res.words.forEach((w) => {
      const span = el("span", "lt-word " + (w.ok ? "is-ok" : "is-bad"), (w.ok ? "✓ " : "✗ ") + w.word);
      words.appendChild(span);
      words.appendChild(document.createTextNode(" "));
    });
    $("lt-speaking-transcript").textContent = "Heard: " + (res.transcript || "(nothing)");
    $("lt-speaking-note").textContent = res.note || "";
  }

  function backToCourses() {
    $("lt-course-view").hidden = true;
    $("lt-home").hidden = false;
    resetRecorder();
    refreshCourses();
  }

  // =======================================================================
  // init
  // =======================================================================

  function init() {
    if (initialized) return;
    if (!$("lt-author-form")) return; // not on the Atelier page
    initialized = true;
    loadConfig().catch(() => {});
    wireAuthorForm();
    wireImport();
    wireSpeaking();
    const back = $("lt-course-back");
    if (back) back.addEventListener("click", (e) => (e.preventDefault(), backToCourses()));
    // "Export this course" in the open course (KI-132: it had no handler).
    const exportOpen = $("lt-course-export");
    if (exportOpen) {
      exportOpen.addEventListener("click", () => {
        showError("lt-lesson-error", "");
        if (openCourse) exportCourse(openCourse.id, "lt-lesson-error");
      });
    }
  }

  // Leaving: close the microphone at once, not when the server has answered.
  document.addEventListener("atelier:leaving", resetRecorder);

  // React to the sub-module being opened/left (atelier.js dispatches this).
  document.addEventListener("atelier:switch", (event) => {
    const detail = (event && event.detail) || {};
    if (detail.module === "language_teacher") {
      init();
      loadConfig().then(refreshCourses).catch(() => {});
    } else if (detail.previous === "language_teacher") {
      // Left Language Teacher -> the server wiped its session; drop local state.
      openCourse = null;
      lessonMedia = null;
      const cv = $("lt-course-view");
      const home = $("lt-home");
      if (cv) cv.hidden = true;
      if (home) home.hidden = false;
    }
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.languageTeacherApi = api;
})(window);
