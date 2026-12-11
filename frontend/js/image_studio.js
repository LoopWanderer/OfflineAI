/*
 * image_studio.js -- the Image Studio page: mode switcher shell (Task 2.2).
 *
 * Drives frontend/pages/image_studio.html against
 * backend/products/image_studio/service.py:
 *
 *   GET  /api/image_studio/subject/loras         -> {loras: [...]} (pure data)
 *   POST /api/image_studio/generate              -> a JOB (t2i/i2i/reference)
 *   POST /api/image_studio/inpaint                -> a JOB (inpaint/outpaint)
 *   POST /api/image_studio/removebg               -> a JOB (removebg/replacebg)
 *   POST /api/image_studio/upscale                -> a JOB
 *   POST /api/image_studio/facerestore             -> a JOB
 *   POST /api/image_studio/enhance                -> a JOB (CPU fix + optional detail/restore + upscale)
 *   POST /api/image_studio/staging/lookaround     -> a JOB (one room's 360 view for the look-around tour)
 *   POST /api/image_studio/sketch                 -> a JOB (Q5_K_S + ControlNet)
 *   POST /api/image_studio/style                  -> a JOB (Q5_K_S + ControlNet [+IP-Adapter, same pass])
 *   POST /api/image_studio/tryon                  -> a JOB
 *   POST /api/image_studio/subject/train          -> a JOB (no images; epoch/loss meta)
 *   POST /api/image_studio/subject/lora/upload    -> {id, label, trigger_word, ...} (multipart, synchronous)
 *   POST /api/image_studio/subject/infer          -> a JOB
 *   POST /api/image_studio/faceswap               -> a JOB
 *   POST /api/image_studio/childface               -> a JOB
 *   GET  /api/image_studio/job/{id}               -> the SHARED poll every
 *                                                     mode's progress bar reads
 *
 * Every JOB is `{id, product_id, mode, status, progress, phase, images, error,
 * meta}`. `status` is pending|running|complete|error|cancelled; `images` is a
 * list of `{index, filename, mime, data_url}` (a base64 PNG embedded directly
 * -- no separate file fetch).
 *
 * Opening this page loads no models (01_PROJECT_DESIGN.md "When models load
 * and unload" -- the lazy-load rule): clicking a mode button only toggles
 * which `.studio-view` is visible, and clicking a sub-mode pill only toggles
 * which `[data-show-for]` fields are visible -- neither fetches anything.
 * Only a form's Submit loads a model. Generate is REAL as of Task 2.3: its
 * Submit lazy-loads the Flux fp8 base through the Model Manager and runs a
 * ComfyUI workflow recipe (with the fp8->Q5_K_S OOM fallback). The other modes
 * are still Task-2.2 stubs that touch no Model Manager (Tasks 2.4-2.9 wire
 * their real recipes the same way).
 *
 * Plain JS, no framework, no build step, no CDN.
 */

(function (global) {
  "use strict";

  // -------------------------------------------------------------------------
  // Fetch helpers (mirrors api.js / text_hub.js's error convention).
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

  const imageStudioApi = {
    generate(payload) {
      return postJSON("/api/image_studio/generate", payload);
    },
    inpaint(payload) {
      return postJSON("/api/image_studio/inpaint", payload);
    },
    removebg(payload) {
      return postJSON("/api/image_studio/removebg", payload);
    },
    upscale(payload) {
      return postJSON("/api/image_studio/upscale", payload);
    },
    facerestore(payload) {
      return postJSON("/api/image_studio/facerestore", payload);
    },
    enhance(payload) {
      return postJSON("/api/image_studio/enhance", payload);
    },
    sketch(payload) {
      return postJSON("/api/image_studio/sketch", payload);
    },
    style(payload) {
      return postJSON("/api/image_studio/style", payload);
    },
    tryon(payload) {
      return postJSON("/api/image_studio/tryon", payload);
    },
    tryonMask(payload) {
      return postJSON("/api/image_studio/tryon/mask", payload);
    },
    subjectCaption(payload) {
      return postJSON("/api/image_studio/subject/caption", payload);
    },
    subjectTrain(payload) {
      return postJSON("/api/image_studio/subject/train", payload);
    },
    subjectTrainStatus() {
      return requestJSON("/api/image_studio/subject/train/status");
    },
    subjectTrainCancel(payload) {
      return postJSON("/api/image_studio/subject/train/cancel", payload || {});
    },
    subjectInfer(payload) {
      return postJSON("/api/image_studio/subject/infer", payload);
    },
    listLoras() {
      return requestJSON("/api/image_studio/subject/loras");
    },
    /** POST /api/image_studio/subject/lora/upload (multipart) -> the LoraInfo entry. */
    uploadLora(file, meta) {
      const form = new FormData();
      // The route params are `file: UploadFile`, `label`/`trigger_word`: Form(str).
      form.append("file", file, file.name);
      form.append("label", (meta && meta.label) || "");
      form.append("trigger_word", (meta && meta.trigger_word) || "");
      return requestJSON("/api/image_studio/subject/lora/upload", { method: "POST", body: form });
    },
    faceswap(payload) {
      return postJSON("/api/image_studio/faceswap", payload);
    },
    childface(payload) {
      return postJSON("/api/image_studio/childface", payload);
    },
    /** POST /api/image_studio/staging/structure -> a shared image job (Task 3.1). */
    stagingStructure(payload) {
      return postJSON("/api/image_studio/staging/structure", payload);
    },
    /** GET /api/image_studio/staging/presets -> style/room/palette/aspect pickers (Task 3.2). */
    stagingPresets() {
      return requestJSON("/api/image_studio/staging/presets");
    },
    /** POST /api/image_studio/staging/{furnish|restyle|exterior} -> a JOB (Task 3.2). */
    staging(mode, payload) {
      return postJSON(`/api/image_studio/staging/${encodeURIComponent(mode)}`, payload);
    },
    /** POST /api/image_studio/staging/place_furniture -> a JOB (Task 3.3). */
    placeFurniture(payload) {
      return postJSON("/api/image_studio/staging/place_furniture", payload);
    },
    /** POST /api/image_studio/staging/multiview -> a JOB of N angle stills (Task 3.4). */
    multiview(payload) {
      return postJSON("/api/image_studio/staging/multiview", payload);
    },
    /** POST /api/image_studio/staging/sweep -> a JOB carrying a short clip (Task 3.4). */
    sweep(payload) {
      return postJSON("/api/image_studio/staging/sweep", payload);
    },
    /** GET /api/image_studio/staging/sweep/capability -> is the sweep offered? (Task 3.4). */
    sweepCapability() {
      return requestJSON("/api/image_studio/staging/sweep/capability");
    },
    /** POST /api/image_studio/staging/touch_up -> a JOB (Task 3.5, Fill Q5_K_S). */
    stagingTouchUp(payload) {
      return postJSON("/api/image_studio/staging/touch_up", payload);
    },
    /** POST /api/image_studio/staging/upscale -> a JOB (Task 3.5, base-independent). */
    stagingUpscale(payload) {
      return postJSON("/api/image_studio/staging/upscale", payload);
    },
    /** POST /api/image_studio/staging/lookaround -> a JOB (one room's 360 view). */
    lookaround(payload) {
      return postJSON("/api/image_studio/staging/lookaround", payload);
    },
    /** POST /api/image_studio/image_3d/reconstruct -> a JOB carrying a mesh (Task 4.1). */
    reconstruct3d(payload) {
      return postJSON("/api/image_studio/image_3d/reconstruct", payload);
    },
    getJob(jobId) {
      return requestJSON(`/api/image_studio/job/${encodeURIComponent(jobId)}`);
    },
  };

  // -------------------------------------------------------------------------
  // Small helpers shared by every mode's submit handler.
  // -------------------------------------------------------------------------

  function numberOrNull(value) {
    if (value === "" || value === null || value === undefined) {
      return null;
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  // -------------------------------------------------------------------------
  // Mode switcher -- pure client-side view toggling, no fetch.
  // -------------------------------------------------------------------------

  function wireNav() {
    const buttons = Array.from(document.querySelectorAll(".studio-mode"));
    const views = new Map(
      Array.from(document.querySelectorAll(".studio-view")).map((view) => [view.dataset.mode, view])
    );

    function activate(modeId) {
      buttons.forEach((button) => {
        const active = button.dataset.mode === modeId;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      views.forEach((view, id) => {
        view.hidden = id !== modeId;
      });
    }

    buttons.forEach((button) => button.addEventListener("click", () => activate(button.dataset.mode)));
  }

  // -------------------------------------------------------------------------
  // Sub-mode pill groups -- clicking a pill toggles which `[data-show-for]`
  // sibling fields are visible (scoped to the pill's own value set, so two
  // independent pill groups in the same view -- e.g. Custom Subject's
  // Train/Infer AND Person/Object -- never fight over the same fields) and
  // fires a "studio-pill-change" event mode-specific code can listen for.
  // -------------------------------------------------------------------------

  function wirePillGroup(pillsEl) {
    const scope = pillsEl.closest(".studio-view") || document;
    const buttons = Array.from(pillsEl.querySelectorAll(".studio-pill"));
    const validValues = new Set(buttons.map((b) => b.dataset.value));

    function relevantTargets() {
      return Array.from(scope.querySelectorAll("[data-show-for]")).filter((el) => {
        const values = el.dataset.showFor.split(",").map((s) => s.trim());
        return values.every((v) => validValues.has(v));
      });
    }

    function activate(value) {
      pillsEl.dataset.value = value;
      buttons.forEach((button) => {
        const active = button.dataset.value === value;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      relevantTargets().forEach((el) => {
        const values = el.dataset.showFor.split(",").map((s) => s.trim());
        el.hidden = !values.includes(value);
      });
      pillsEl.dispatchEvent(new CustomEvent("studio-pill-change", { detail: { value } }));
    }

    buttons.forEach((button) => button.addEventListener("click", () => activate(button.dataset.value)));
    activate(pillsEl.dataset.value || (buttons[0] && buttons[0].dataset.value));
  }

  function wireAllPillGroups() {
    document.querySelectorAll(".studio-pills").forEach(wirePillGroup);
  }

  // -------------------------------------------------------------------------
  // Upload slots -- click-to-pick / drag-and-drop image dropzones. Every
  // slot's queued images (base64 data URLs, never uploaded until Submit) live
  // in `uploadSlots`; `slotRenderers`/`slotMax` let "use as input" (below)
  // re-populate a slot from a result thumbnail.
  // -------------------------------------------------------------------------

  const uploadSlots = {}; // slotId -> [{dataUrl, name}]
  const slotRenderers = {}; // slotId -> () => void (re-renders its preview row)
  const slotMax = {}; // slotId -> max image count

  function wireUploadSlot(dropzoneEl) {
    const slotId = dropzoneEl.dataset.uploadSlot;
    const max = parseInt(dropzoneEl.dataset.maxImages, 10) || 1;
    const fileInput = dropzoneEl.querySelector("input[type=file]");
    const previewEl = document.querySelector(`[data-preview-slot="${slotId}"]`);
    uploadSlots[slotId] = uploadSlots[slotId] || [];
    slotMax[slotId] = max;

    function renderPreview() {
      if (!previewEl) {
        return;
      }
      previewEl.innerHTML = "";
      uploadSlots[slotId].forEach((item, index) => {
        const thumb = document.createElement("span");
        thumb.className = "studio-thumb";
        const img = document.createElement("img");
        img.src = item.dataUrl;
        img.alt = item.name || "Uploaded image";
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "studio-thumb-remove";
        remove.setAttribute("aria-label", "Remove image");
        remove.textContent = "×"; // ×
        remove.addEventListener("click", (event) => {
          event.stopPropagation();
          uploadSlots[slotId].splice(index, 1);
          renderPreview();
        });
        thumb.appendChild(img);
        thumb.appendChild(remove);
        previewEl.appendChild(thumb);
      });
      // Notify mode-specific code (e.g. the inpaint mask brush) that this
      // slot's images changed -- add, remove, and "use as input" all route
      // through renderPreview(), so this fires for every change.
      document.dispatchEvent(
        new CustomEvent("studio-slot-change", {
          detail: { slotId: slotId, images: uploadSlots[slotId].slice() },
        })
      );
    }
    slotRenderers[slotId] = renderPreview;

    function addFiles(fileList) {
      Array.from(fileList || []).forEach((file) => {
        if (!file || !file.type || file.type.indexOf("image/") !== 0) {
          return;
        }
        if (uploadSlots[slotId].length >= max) {
          return;
        }
        const reader = new FileReader();
        reader.onload = () => {
          if (uploadSlots[slotId].length < max) {
            uploadSlots[slotId].push({ dataUrl: reader.result, name: file.name });
            renderPreview();
          }
        };
        reader.readAsDataURL(file);
      });
    }

    dropzoneEl.addEventListener("click", () => fileInput.click());
    dropzoneEl.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      addFiles(fileInput.files);
      fileInput.value = ""; // allow re-selecting the same file
    });
    ["dragover", "dragleave", "drop"].forEach((type) => {
      dropzoneEl.addEventListener(type, (event) => {
        event.preventDefault();
        if (type === "dragover") {
          dropzoneEl.classList.add("studio-dropzone-active");
        } else {
          dropzoneEl.classList.remove("studio-dropzone-active");
          if (type === "drop" && event.dataTransfer && event.dataTransfer.files) {
            addFiles(event.dataTransfer.files);
          }
        }
      });
    });

    renderPreview();
  }

  function wireAllUploadSlots() {
    // Only wire dropzones that declare a `data-upload-slot` -- the generic slot
    // handler keys off `dataset.uploadSlot` and is image-only, so a mode with a
    // bespoke dropzone manages its own input.
    document.querySelectorAll(".studio-dropzone[data-upload-slot]").forEach(wireUploadSlot);
  }

  function slotImages(slotId) {
    return (uploadSlots[slotId] || []).map((item) => item.dataUrl);
  }

  // "Use as input" (iterative editing): push a result image back into an
  // upload slot as if the user had just picked it.
  function useAsInput(slotId, dataUrl) {
    const max = slotMax[slotId] || 1;
    uploadSlots[slotId] = [{ dataUrl, name: "result.png" }].slice(0, max);
    const render = slotRenderers[slotId];
    if (render) {
      render();
    }
  }

  // Generate's input-image field only shows for i2i/reference -- switch the
  // sub-mode pill to i2i first so "use as input" is visibly populated.
  function ensureGenerateInputVisible() {
    const pills = document.getElementById("generate-submode-pills");
    if (pills && pills.dataset.value === "t2i") {
      const i2iButton = pills.querySelector('.studio-pill[data-value="i2i"]');
      if (i2iButton) {
        i2iButton.click();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Lightbox -- click any result thumbnail to zoom (one overlay, shared).
  // -------------------------------------------------------------------------

  function openLightbox(dataUrl) {
    const lightbox = document.getElementById("studio-lightbox");
    const img = document.getElementById("studio-lightbox-img");
    if (!lightbox || !img) {
      return;
    }
    img.src = dataUrl;
    lightbox.hidden = false;
  }

  function wireLightbox() {
    const lightbox = document.getElementById("studio-lightbox");
    const closeBtn = document.getElementById("studio-lightbox-close");
    const img = document.getElementById("studio-lightbox-img");
    if (!lightbox) {
      return;
    }
    function close() {
      lightbox.hidden = true;
      img.src = "";
    }
    closeBtn.addEventListener("click", close);
    lightbox.addEventListener("click", (event) => {
      if (event.target === lightbox) {
        close();
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !lightbox.hidden) {
        close();
      }
    });
  }

  // -------------------------------------------------------------------------
  // The shared results grid -- one card per output image: click to zoom, a
  // download link, and (when the mode names a primary upload slot) a "use as
  // input" button for iterative chains.
  // -------------------------------------------------------------------------

  function renderResultsGrid(gridKey, images, options) {
    const opts = options || {};
    const grid = document.getElementById(`${gridKey}-grid`);
    const empty = document.getElementById(`${gridKey}-empty`);
    if (!grid) {
      return;
    }
    grid.innerHTML = "";
    (images || []).forEach((image) => {
      const card = document.createElement("div");
      card.className = "studio-thumb-card";

      const imgEl = document.createElement("img");
      imgEl.src = image.data_url;
      imgEl.alt = image.filename || "Result";
      imgEl.addEventListener("click", () => openLightbox(image.data_url));
      card.appendChild(imgEl);

      const actions = document.createElement("div");
      actions.className = "studio-thumb-actions";

      const downloadLink = document.createElement("a");
      downloadLink.className = "studio-thumb-btn";
      downloadLink.href = image.data_url;
      downloadLink.download = image.filename || "result.png";
      downloadLink.textContent = "Download";
      actions.appendChild(downloadLink);

      if (opts.primarySlot) {
        const useButton = document.createElement("button");
        useButton.type = "button";
        useButton.className = "studio-thumb-btn";
        useButton.textContent = opts.primaryLabel || "Use as input";
        useButton.addEventListener("click", () => {
          const slotId = typeof opts.primarySlot === "function" ? opts.primarySlot() : opts.primarySlot;
          if (slotId) {
            useAsInput(slotId, image.data_url);
          }
        });
        actions.appendChild(useButton);
      }

      card.appendChild(actions);
      grid.appendChild(card);
    });
    if (empty) {
      empty.hidden = (images || []).length > 0;
    }
  }

  function showJobError(key, message) {
    const el = document.getElementById(`${key}-job-error`);
    if (el) {
      el.textContent = message || "";
      el.hidden = !message;
    }
  }

  // -------------------------------------------------------------------------
  // The shared job poll -- every mode's progress bar reads
  // GET /api/image_studio/job/{id}. Keyed by a per-pane string so a fresh
  // submission supersedes (and stops) a still-running poll from the same
  // pane, instead of two polls racing to update the same DOM.
  // -------------------------------------------------------------------------

  const POLL_INTERVAL_MS = 400;
  const activePolls = {}; // key -> {jobId, timer}

  // `onUpdate(job)` (optional) fires on every poll tick with the live job --
  // the trainer pane uses it to render epoch/step/loss stats + the loss curve.
  function pollJob(key, jobId, ids, onDone, onError, onUpdate) {
    const previous = activePolls[key];
    if (previous && previous.timer) {
      clearTimeout(previous.timer);
    }
    const state = { jobId, timer: null };
    activePolls[key] = state;

    const progressEl = document.getElementById(ids.progressId);
    const phaseEl = document.getElementById(ids.phaseId);
    const fillEl = document.getElementById(ids.fillId);
    if (progressEl) {
      progressEl.hidden = false;
    }

    function finish(action) {
      if (activePolls[key] === state) {
        delete activePolls[key];
      }
      if (progressEl) {
        progressEl.hidden = true;
      }
      action();
    }

    function tick() {
      if (activePolls[key] !== state) {
        return; // superseded by a newer submission
      }
      imageStudioApi
        .getJob(jobId)
        .then((job) => {
          if (activePolls[key] !== state) {
            return;
          }
          if (phaseEl) {
            phaseEl.textContent = job.phase || "Working…";
          }
          if (fillEl) {
            fillEl.style.width = Math.round((job.progress || 0) * 100) + "%";
          }
          if (onUpdate) {
            onUpdate(job);
          }
          if (job.status === "complete") {
            finish(() => onDone(job));
          } else if (job.status === "error") {
            finish(() => onError(job.error || "the job failed"));
          } else if (job.status === "cancelled") {
            finish(() => onError("cancelled"));
          } else {
            state.timer = setTimeout(tick, POLL_INTERVAL_MS);
          }
        })
        .catch((err) => {
          if (activePolls[key] === state) {
            finish(() => onError(err.message));
          }
        });
    }
    tick();
  }

  // -------------------------------------------------------------------------
  // Generate -- text-to-image / image-to-image / reference-guided.
  // -------------------------------------------------------------------------

  function wireGenerate() {
    const form = document.getElementById("generate-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("generate-submit");
    const errorEl = document.getElementById("generate-error");
    const stepsInput = document.getElementById("generate-steps");
    const stepsValue = document.getElementById("generate-steps-value");
    const guidanceInput = document.getElementById("generate-guidance");
    const guidanceValue = document.getElementById("generate-guidance-value");
    const denoiseInput = document.getElementById("generate-denoise");
    const denoiseValue = document.getElementById("generate-denoise-value");
    const controlSelect = document.getElementById("generate-control");
    const pills = document.getElementById("generate-submode-pills");

    stepsInput.addEventListener("input", () => {
      stepsValue.textContent = stepsInput.value;
    });
    guidanceInput.addEventListener("input", () => {
      guidanceValue.textContent = guidanceInput.value;
    });
    denoiseInput.addEventListener("input", () => {
      denoiseValue.textContent = denoiseInput.value;
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const prompt = document.getElementById("generate-prompt").value.trim();
      if (!prompt) {
        return;
      }
      const subMode = pills.dataset.value;
      const [width, height] = document.getElementById("generate-size").value.split("x").map(Number);
      const images =
        subMode === "reference"
          ? slotImages("generate-ref")
          : subMode === "i2i"
          ? slotImages("generate-input")
          : [];
      if ((subMode === "i2i" || subMode === "reference") && images.length === 0) {
        errorEl.textContent = "Upload at least one image for this sub-mode.";
        errorEl.hidden = false;
        return;
      }

      submit.disabled = true;
      showJobError("generate", null);
      try {
        const job = await imageStudioApi.generate({
          mode: subMode,
          prompt: prompt,
          images: images,
          width: width,
          height: height,
          steps: Number(stepsInput.value),
          guidance: Number(guidanceInput.value),
          seed: numberOrNull(document.getElementById("generate-seed").value),
          batch: Number(document.getElementById("generate-batch").value),
          // img2img denoise strength (backend ignores it for t2i/reference);
          // reference structure control mode (backend forces "none" otherwise).
          denoise: Number(denoiseInput.value),
          control: controlSelect.value,
        });
        pollJob(
          "generate",
          job.id,
          { progressId: "generate-progress", phaseId: "generate-phase", fillId: "generate-progress-fill" },
          (finished) => {
            renderResultsGrid("generate", finished.images, {
              primarySlot: () => {
                ensureGenerateInputVisible();
                return "generate-input";
              },
            });
            submit.disabled = false;
          },
          (message) => {
            showJobError("generate", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Edit -- inpaint/outpaint, background removal/replace, upscale, restore.
  // -------------------------------------------------------------------------

  function wireEdit() {
    const form = document.getElementById("edit-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("edit-submit");
    const errorEl = document.getElementById("edit-error");
    const pills = document.getElementById("edit-submode-pills");
    const outpaintToggle = document.getElementById("edit-outpaint-toggle");
    const directionField = document.getElementById("edit-direction-field");
    const paintBlock = document.getElementById("edit-inpaint-paint");
    const bgReplaceToggle = document.getElementById("edit-bg-replace-toggle");
    const bgPromptField = document.getElementById("edit-bg-prompt-field");
    const restoreStrength = document.getElementById("edit-restore-strength");
    const restoreStrengthValue = document.getElementById("edit-restore-strength-value");
    const brushSize = document.getElementById("edit-brush-size");
    const brushSizeValue = document.getElementById("edit-brush-size-value");
    const maskClear = document.getElementById("edit-mask-clear");
    const maskHint = document.getElementById("edit-mask-hint");

    // The inpaint mask-brush canvas (frontend/js/mask_brush.js): paint the
    // region to regenerate directly over the uploaded image.
    const maskBrush =
      global.OfflineAI && global.OfflineAI.createMaskBrush
        ? global.OfflineAI.createMaskBrush({ stage: "edit-mask-stage", brushSize: Number(brushSize && brushSize.value) || 32 })
        : null;

    if (brushSize) {
      brushSize.addEventListener("input", () => {
        if (brushSizeValue) {
          brushSizeValue.textContent = brushSize.value;
        }
        if (maskBrush) {
          maskBrush.setBrushSize(Number(brushSize.value));
        }
      });
    }
    if (maskClear && maskBrush) {
      maskClear.addEventListener("click", () => maskBrush.clear());
    }

    // Keep the mask brush's image in sync with the shared "edit-image" upload
    // slot (upload, remove, or "use as input" from a prior result -> chains).
    function syncMaskImage() {
      if (!maskBrush) {
        return;
      }
      const images = slotImages("edit-image");
      maskBrush.setImage(images.length ? images[0] : null);
      if (maskHint) {
        maskHint.hidden = images.length > 0;
      }
    }
    document.addEventListener("studio-slot-change", (event) => {
      if (event.detail && event.detail.slotId === "edit-image") {
        syncMaskImage();
      }
    });

    restoreStrength.addEventListener("input", () => {
      restoreStrengthValue.textContent = restoreStrength.value;
    });
    // The inpaint pane shows the paint canvas OR the outpaint direction picker,
    // never both -- outpainting generates its own mask from the padding.
    function refreshInpaintMode() {
      directionField.hidden = !outpaintToggle.checked;
      if (paintBlock) {
        paintBlock.hidden = outpaintToggle.checked;
      }
    }
    outpaintToggle.addEventListener("change", refreshInpaintMode);
    refreshInpaintMode();
    bgReplaceToggle.addEventListener("change", () => {
      bgPromptField.hidden = !bgReplaceToggle.checked;
    });

    const SUBMIT_LABELS = {
      inpaint: () => (outpaintToggle.checked ? "Outpaint" : "Inpaint"),
      bg: () => (bgReplaceToggle.checked ? "Replace background" : "Remove background"),
      upscale: () => "Upscale",
      facerestore: () => "Restore face",
    };
    function refreshSubmitLabel() {
      const label = SUBMIT_LABELS[pills.dataset.value];
      submit.textContent = label ? label() : "Apply";
    }
    pills.addEventListener("studio-pill-change", refreshSubmitLabel);
    outpaintToggle.addEventListener("change", refreshSubmitLabel);
    bgReplaceToggle.addEventListener("change", refreshSubmitLabel);
    refreshSubmitLabel();

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const images = slotImages("edit-image");
      if (images.length === 0) {
        errorEl.textContent = "Upload an image first.";
        errorEl.hidden = false;
        return;
      }
      const image = images[0];
      const subMode = pills.dataset.value;

      // Inpaint (not outpaint) needs a painted mask -- FLUX.1-Fill regenerates
      // exactly the brushed region, so an empty mask is a no-op to catch early.
      let inpaintMask = null;
      if (subMode === "inpaint" && !outpaintToggle.checked) {
        inpaintMask = maskBrush ? maskBrush.exportMask() : null;
        if (!inpaintMask) {
          errorEl.textContent = "Paint the region you want to change on the image first.";
          errorEl.hidden = false;
          return;
        }
      }

      submit.disabled = true;
      showJobError("edit", null);
      try {
        let job;
        if (subMode === "inpaint") {
          job = await imageStudioApi.inpaint({
            image: image,
            mask: inpaintMask,
            prompt: document.getElementById("edit-inpaint-prompt").value,
            outpaint: outpaintToggle.checked,
            direction: document.getElementById("edit-direction").value,
          });
        } else if (subMode === "bg") {
          job = await imageStudioApi.removebg({
            image: image,
            replace: bgReplaceToggle.checked,
            prompt: bgReplaceToggle.checked ? document.getElementById("edit-bg-prompt").value : null,
          });
        } else if (subMode === "upscale") {
          job = await imageStudioApi.upscale({
            image: image,
            scale: Number(document.getElementById("edit-upscale-factor").value),
          });
        } else {
          job = await imageStudioApi.facerestore({
            image: image,
            strength: Number(restoreStrength.value),
          });
        }
        pollJob(
          "edit",
          job.id,
          { progressId: "edit-progress", phaseId: "edit-phase", fillId: "edit-progress-fill" },
          (finished) => {
            renderResultsGrid("edit", finished.images, { primarySlot: "edit-image" });
            submit.disabled = false;
          },
          (message) => {
            showJobError("edit", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Sketch -> Image -- Flux GGUF Q5_K_S + ControlNet (MistoLine / Union) with
  // an MLSD/lineart preprocessor on the uploaded sketch (Task 2.5).
  // -------------------------------------------------------------------------

  function wireSketch() {
    const form = document.getElementById("sketch-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("sketch-submit");
    const errorEl = document.getElementById("sketch-error");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const prompt = document.getElementById("sketch-prompt").value.trim();
      const image = slotImages("sketch-image")[0];
      if (!image) {
        errorEl.textContent = "Upload a sketch first.";
        errorEl.hidden = false;
        return;
      }
      if (!prompt) {
        errorEl.textContent = "Describe what the sketch should become.";
        errorEl.hidden = false;
        return;
      }
      const [width, height] = document.getElementById("sketch-size").value.split("x").map(Number);
      submit.disabled = true;
      showJobError("sketch", null);
      try {
        const job = await imageStudioApi.sketch({
          image: image,
          prompt: prompt,
          control: document.getElementById("sketch-control").value,
          preprocessor: document.getElementById("sketch-preprocessor").value,
          width: width,
          height: height,
        });
        pollJob(
          "sketch",
          job.id,
          { progressId: "sketch-progress", phaseId: "sketch-phase", fillId: "sketch-progress-fill" },
          (finished) => {
            renderResultsGrid("sketch", finished.images, { primarySlot: "sketch-image" });
            submit.disabled = false;
          },
          (message) => {
            showJobError("sketch", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Style Transfer -- Flux GGUF Q5_K_S + Union ControlNet (soft-edge/depth from
  // the content image) + a style prompt; an optional style-reference image adds
  // IP-Adapter in the same pass (style_stacked.json, KI-105; Task 2.5).
  // -------------------------------------------------------------------------

  function wireStyle() {
    const form = document.getElementById("style-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("style-submit");
    const errorEl = document.getElementById("style-error");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const prompt = document.getElementById("style-prompt").value.trim();
      const content = slotImages("style-content")[0];
      const styleRef = slotImages("style-ref")[0] || null; // optional (adds IP-Adapter)
      if (!content) {
        errorEl.textContent = "Upload a content image first.";
        errorEl.hidden = false;
        return;
      }
      if (!prompt) {
        errorEl.textContent = "Describe the target style.";
        errorEl.hidden = false;
        return;
      }
      const [width, height] = document.getElementById("style-size").value.split("x").map(Number);
      submit.disabled = true;
      showJobError("style", null);
      try {
        const job = await imageStudioApi.style({
          image: content,
          prompt: prompt,
          structure: document.getElementById("style-structure").value,
          style_reference: styleRef,
          width: width,
          height: height,
        });
        pollJob(
          "style",
          job.id,
          { progressId: "style-progress", phaseId: "style-phase", fillId: "style-progress-fill" },
          (finished) => {
            renderResultsGrid("style", finished.images, { primarySlot: "style-content" });
            submit.disabled = false;
          },
          (message) => {
            showJobError("style", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Before/after slider -- drag to wipe between an original and a result image
  // (Task 2.6 Try-On result view). Pure client-side; no fetch.
  // -------------------------------------------------------------------------

  function showBeforeAfter(key, beforeUrl, afterUrl) {
    const figure = document.getElementById(`${key}-beforeafter`);
    const beforeImg = document.getElementById(`${key}-ba-before`);
    const afterImg = document.getElementById(`${key}-ba-after`);
    const wrap = afterImg && afterImg.closest(".ba-wrap");
    const clip = document.getElementById(`${key}-ba-clip`);
    const divider = document.getElementById(`${key}-ba-divider`);
    const slider = document.getElementById(`${key}-ba-slider`);
    if (!figure || !beforeImg || !afterImg || !clip || !slider || !wrap) {
      return;
    }
    beforeImg.src = beforeUrl;
    afterImg.src = afterUrl;

    function apply(value) {
      clip.style.width = value + "%";
      if (divider) {
        divider.style.left = value + "%";
      }
    }
    // Pin the (absolutely-positioned) before image to the wrap's pixel width so
    // its visible slice lines up 1:1 with the after image beneath it. Recompute
    // once the after image has laid out, and on window resize.
    function sizeBefore() {
      const px = wrap.clientWidth;
      if (px > 0) {
        beforeImg.style.width = px + "px";
      }
    }

    slider.value = 50;
    apply(50);
    // Rebind cleanly on each result (avoid stacking listeners across submits).
    slider.oninput = () => apply(Number(slider.value));
    // Unhide BEFORE measuring so `wrap.clientWidth` is non-zero even when the
    // after image is already cached (the onload path wouldn't fire then).
    figure.hidden = false;
    afterImg.onload = sizeBefore;
    if (afterImg.complete) {
      sizeBefore();
    }
    if (!showBeforeAfter._resizeBound) {
      window.addEventListener("resize", () => {
        document.querySelectorAll(".studio-beforeafter:not([hidden]) .ba-wrap").forEach((w) => {
          const bImg = w.querySelector(".ba-before");
          if (bImg && w.clientWidth > 0) {
            bImg.style.width = w.clientWidth + "px";
          }
        });
      });
      showBeforeAfter._resizeBound = true;
    }
  }

  // -------------------------------------------------------------------------
  // Try-On -- CatVTON-Flux: person + garment (uploaded or designed), automatic
  // clothing mask with a manual mask-brush fallback, before/after result.
  // -------------------------------------------------------------------------

  function wireTryOn() {
    const form = document.getElementById("tryon-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("tryon-submit");
    const errorEl = document.getElementById("tryon-error");
    const categoryEl = document.getElementById("tryon-category");
    const maskModeEl = document.getElementById("tryon-mask-mode");
    const brushSize = document.getElementById("tryon-brush-size");
    const brushSizeValue = document.getElementById("tryon-brush-size-value");
    const maskClear = document.getElementById("tryon-mask-clear");
    const maskHint = document.getElementById("tryon-mask-hint");
    const previewBtn = document.getElementById("tryon-mask-preview-btn");
    const previewWrap = document.getElementById("tryon-mask-preview");
    const previewImg = document.getElementById("tryon-mask-preview-img");

    function maskMode() {
      return maskModeEl ? maskModeEl.dataset.value : "auto";
    }

    // The manual mask-brush canvas (shared frontend/js/mask_brush.js): paint the
    // clothing region to replace directly over the person photo.
    const maskBrush =
      global.OfflineAI && global.OfflineAI.createMaskBrush
        ? global.OfflineAI.createMaskBrush({ stage: "tryon-mask-stage", brushSize: Number(brushSize && brushSize.value) || 36 })
        : null;

    if (brushSize) {
      brushSize.addEventListener("input", () => {
        if (brushSizeValue) {
          brushSizeValue.textContent = brushSize.value;
        }
        if (maskBrush) {
          maskBrush.setBrushSize(Number(brushSize.value));
        }
      });
    }
    if (maskClear && maskBrush) {
      maskClear.addEventListener("click", () => maskBrush.clear());
    }

    // Keep the mask brush + preview in sync with the person upload slot.
    function syncPerson() {
      const person = slotImages("tryon-person")[0] || null;
      if (maskBrush) {
        maskBrush.setImage(person);
      }
      if (maskHint) {
        maskHint.hidden = !!person;
      }
      // A new person invalidates any shown auto-mask preview.
      if (previewWrap) {
        previewWrap.hidden = true;
      }
    }
    document.addEventListener("studio-slot-change", (event) => {
      if (event.detail && event.detail.slotId === "tryon-person") {
        syncPerson();
      }
    });

    // Automatic mask preview (design: "automatic first"). Loads no Flux base.
    if (previewBtn) {
      previewBtn.addEventListener("click", async () => {
        errorEl.hidden = true;
        const person = slotImages("tryon-person")[0];
        if (!person) {
          errorEl.textContent = "Upload a person photo first.";
          errorEl.hidden = false;
          return;
        }
        previewBtn.disabled = true;
        previewBtn.textContent = "Detecting…";
        try {
          const result = await imageStudioApi.tryonMask({
            person_image: person,
            category: categoryEl ? categoryEl.value : "upper",
          });
          if (previewImg) {
            previewImg.src = result.mask;
          }
          if (previewWrap) {
            previewWrap.hidden = false;
          }
        } catch (err) {
          errorEl.textContent = err.message;
          errorEl.hidden = false;
        } finally {
          previewBtn.disabled = false;
          previewBtn.textContent = "Preview detected mask";
        }
      });
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const person = slotImages("tryon-person")[0];
      const garment = slotImages("tryon-garment")[0];
      if (!person || !garment) {
        errorEl.textContent = "Add both a person photo and a garment (upload or design one).";
        errorEl.hidden = false;
        return;
      }

      // Manual mask mode: require a painted mask (else the auto path would run
      // anyway -- make the user's intent explicit, mirroring the Edit inpaint UX).
      let manualMask = null;
      if (maskMode() === "manual") {
        manualMask = maskBrush ? maskBrush.exportMask() : null;
        if (!manualMask) {
          errorEl.textContent = "Paint the clothing region to replace, or switch the mask to Automatic.";
          errorEl.hidden = false;
          return;
        }
      }

      submit.disabled = true;
      showJobError("tryon", null);
      try {
        const job = await imageStudioApi.tryon({
          person_image: person,
          garment_image: garment,
          category: categoryEl ? categoryEl.value : "upper",
          mask: manualMask, // null -> the backend auto-detects the clothing region
        });
        pollJob(
          "tryon",
          job.id,
          { progressId: "tryon-progress", phaseId: "tryon-phase", fillId: "tryon-progress-fill" },
          (finished) => {
            renderResultsGrid("tryon", finished.images, { primarySlot: "tryon-person" });
            // Compare the original person with the try-on result.
            if (finished.images && finished.images.length) {
              showBeforeAfter("tryon", person, finished.images[0].data_url);
            }
            submit.disabled = false;
          },
          (message) => {
            showJobError("tryon", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Clothes designer -- generate a garment via the Generate T2I recipe, then
  // feed it into the try-on garment slot in one click (Task 2.6, §4.2).
  // -------------------------------------------------------------------------

  function wireTryOnDesigner() {
    const submit = document.getElementById("tryon-design-submit");
    if (!submit) {
      return;
    }
    const promptEl = document.getElementById("tryon-design-prompt");
    const errorEl = document.getElementById("tryon-design-error");

    submit.addEventListener("click", async () => {
      errorEl.hidden = true;
      const prompt = (promptEl.value || "").trim();
      if (!prompt) {
        errorEl.textContent = "Describe the garment to design.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("tryon-design", null);
      try {
        // The Generate T2I recipe, with a garment-isolating suffix so the output
        // is a clean garment (the best raw material for the try-on concat). This
        // string mirrors config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX (a
        // no-build static site can't read Python config) -- keep the two in sync.
        const job = await imageStudioApi.generate({
          mode: "t2i",
          prompt:
            prompt +
            ", isolated on a plain white background, product photo, full garment visible, flat lay, studio lighting, no person",
        });
        pollJob(
          "tryon-design",
          job.id,
          {
            progressId: "tryon-design-progress",
            phaseId: "tryon-design-phase",
            fillId: "tryon-design-progress-fill",
          },
          (finished) => {
            // One click feeds the designed garment into the try-on garment slot.
            renderResultsGrid("tryon-design", finished.images, {
              primarySlot: "tryon-garment",
              primaryLabel: "Use for try-on",
            });
            submit.disabled = false;
          },
          (message) => {
            showJobError("tryon-design", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Custom Subject -- Person/Object trainer (Task 2.7) + infer (Task 2.8).
  // -------------------------------------------------------------------------

  function wireSubject() {
    const subPills = document.getElementById("subject-submode-pills");
    if (!subPills) {
      return;
    }
    const kindPills = document.getElementById("subject-kind-pills");

    // -- train: upload -> auto-caption -> REVIEW (mandatory) -> train ---------

    const trainForm = document.getElementById("subject-train-form");
    const trainSubmit = document.getElementById("subject-train-submit");
    const trainError = document.getElementById("subject-train-error");
    const trainSummary = document.getElementById("subject-train-summary");
    const captionSubmit = document.getElementById("subject-caption-submit");
    const captionReview = document.getElementById("subject-caption-review");
    const captionTable = document.getElementById("subject-caption-table");
    const triggerInput = document.getElementById("subject-trigger");
    const statsEl = document.getElementById("subject-train-stats");
    const lossSvg = document.getElementById("subject-loss-curve");
    const lossLine = document.getElementById("subject-loss-polyline");
    const cancelBtn = document.getElementById("subject-train-cancel");
    const downloadLink = document.getElementById("subject-lora-download");

    // The images the current caption set belongs to. Training sends THESE
    // (not the live upload slot) so captions and images can never drift apart.
    let captionedImages = [];

    function showTrainError(message) {
      trainError.textContent = message || "";
      trainError.hidden = !message;
    }

    function renderCaptionTable(images, captions) {
      captionTable.innerHTML = "";
      images.forEach((dataUrl, index) => {
        const row = document.createElement("div");
        row.className = "studio-caption-row";
        const img = document.createElement("img");
        img.src = dataUrl;
        img.alt = `Training image ${index + 1}`;
        const textarea = document.createElement("textarea");
        textarea.value = captions[index] || "";
        textarea.dataset.captionIndex = String(index);
        row.appendChild(img);
        row.appendChild(textarea);
        captionTable.appendChild(row);
      });
      captionReview.hidden = false;
      trainSubmit.disabled = false;
    }

    function reviewedCaptions() {
      return Array.from(captionTable.querySelectorAll("textarea")).map((el) => el.value.trim());
    }

    // Live epoch/step/loss stats + the loss curve, redrawn on every poll tick.
    function renderTrainMeta(job) {
      const meta = job.meta || {};
      const bits = [];
      if (meta.epoch) {
        bits.push(`epoch ${meta.epoch}/${meta.epochs}`);
      }
      if (meta.step) {
        bits.push(`step ${meta.step}/${meta.total_steps}`);
      }
      if (typeof meta.loss === "number") {
        bits.push(`loss ${meta.loss.toFixed(3)}`);
      }
      if (meta.preset) {
        bits.push(`rank ${meta.preset.network_dim}, lr ${meta.preset.learning_rate}`);
      }
      statsEl.textContent = bits.join(" — ");
      const history = meta.loss_history || [];
      if (history.length > 1) {
        const steps = history.map((p) => p[0]);
        const losses = history.map((p) => p[1]);
        const minStep = Math.min.apply(null, steps);
        const maxStep = Math.max.apply(null, steps);
        const minLoss = Math.min.apply(null, losses);
        const maxLoss = Math.max.apply(null, losses);
        const spanStep = maxStep - minStep || 1;
        const spanLoss = maxLoss - minLoss || 1;
        const points = history
          .map((p) => {
            const x = ((p[0] - minStep) / spanStep) * 316 + 2;
            const y = 92 - ((p[1] - minLoss) / spanLoss) * 88;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ");
        lossLine.setAttribute("points", points);
        lossSvg.hidden = false;
      }
    }

    function attachTrainPoll(jobId) {
      cancelBtn.hidden = false;
      pollJob(
        "subject-train",
        jobId,
        {
          progressId: "subject-train-progress",
          phaseId: "subject-train-phase",
          fillId: "subject-train-progress-fill",
        },
        (finished) => {
          trainSummary.hidden = false;
          trainSummary.textContent =
            `${finished.meta.name || ""} (${finished.meta.trigger_word || ""}) — ${finished.phase}`;
          if (finished.meta.download_url) {
            downloadLink.href = finished.meta.download_url;
            downloadLink.textContent =
              `Download LoRA (${finished.meta.lora_filename || finished.meta.lora_id + ".safetensors"})`;
            downloadLink.hidden = false;
          }
          trainSubmit.disabled = false;
          // The freshly trained LoRA belongs in the Infer picker without a
          // page reload -- force the next (or an already-open) Infer tab to
          // refetch the store instead of trusting the cached list.
          refreshLoras({ force: true });
        },
        (message) => {
          showTrainError(message);
          trainSubmit.disabled = false;
        },
        renderTrainMeta
      );
    }

    // Step 1: auto-caption. The trigger word is minted server-side (unique +
    // rare) unless the user typed their own; the captions come back for the
    // MANDATORY review table -- the train button stays disabled until then.
    captionSubmit.addEventListener("click", async () => {
      showTrainError(null);
      const name = document.getElementById("subject-name").value.trim();
      const images = slotImages("subject-train-images");
      if (!name) {
        showTrainError("Name is required before captioning.");
        return;
      }
      if (images.length < 3) {
        showTrainError(`Upload at least 3 training images (10-30 recommended) -- got ${images.length}.`);
        return;
      }
      captionSubmit.disabled = true;
      trainSubmit.disabled = true;
      captionReview.hidden = true;
      try {
        const job = await imageStudioApi.subjectCaption({
          kind: kindPills.dataset.value,
          name: name,
          images: images,
          trigger_word: triggerInput.value.trim() || null,
        });
        pollJob(
          "subject-caption",
          job.id,
          {
            progressId: "subject-caption-progress",
            phaseId: "subject-caption-phase",
            fillId: "subject-caption-progress-fill",
          },
          (finished) => {
            captionedImages = images.slice();
            triggerInput.value = finished.meta.trigger_word || "";
            renderCaptionTable(captionedImages, finished.meta.captions || []);
            captionSubmit.disabled = false;
          },
          (message) => {
            showTrainError(message);
            captionSubmit.disabled = false;
          }
        );
      } catch (err) {
        showTrainError(err.message);
        captionSubmit.disabled = false;
      }
    });

    // Step 3: train, with the reviewed captions.
    trainForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      showTrainError(null);
      const name = document.getElementById("subject-name").value.trim();
      const trigger = triggerInput.value.trim();
      const captions = reviewedCaptions();
      if (!name || !trigger) {
        showTrainError("Name and trigger word are required (caption first -- the trigger is generated there).");
        return;
      }
      if (!captionedImages.length || captions.length !== captionedImages.length) {
        showTrainError("Auto-caption the images and review the captions before training.");
        return;
      }
      trainSubmit.disabled = true;
      trainSummary.hidden = true;
      downloadLink.hidden = true;
      try {
        const job = await imageStudioApi.subjectTrain({
          kind: kindPills.dataset.value,
          name: name,
          trigger_word: trigger,
          images: captionedImages,
          captions: captions,
        });
        attachTrainPoll(job.id);
      } catch (err) {
        showTrainError(err.message);
        trainSubmit.disabled = false;
      }
    });

    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      try {
        await imageStudioApi.subjectTrainCancel({});
      } catch (err) {
        showTrainError(err.message);
      } finally {
        cancelBtn.disabled = false;
      }
    });

    // Re-attach to an overnight run: the run survives leaving the page (only
    // Cancel / Release VRAM abort it), so on load ask the backend whether one
    // is live and resume its progress + loss curve if so.
    imageStudioApi
      .subjectTrainStatus()
      .then((status) => {
        if (status.active && status.job) {
          document.getElementById("subject-name").value = status.job.meta.name || "";
          triggerInput.value = status.job.meta.trigger_word || "";
          attachTrainPoll(status.job.id);
        }
      })
      .catch((err) => console.error("image_studio: train status check failed", err));

    // -- infer -----------------------------------------------------------------

    const inferForm = document.getElementById("subject-infer-form");
    const inferSubmit = document.getElementById("subject-infer-submit");
    const inferError = document.getElementById("subject-infer-error");
    const loraSelect = document.getElementById("subject-lora");
    const strengthInput = document.getElementById("subject-infer-strength");
    const strengthValue = document.getElementById("subject-infer-strength-value");
    const promptInput = document.getElementById("subject-infer-prompt");
    const NO_LORA_OPTION_LABEL = "No LoRA (plain text-to-image)";

    strengthInput.addEventListener("input", () => {
      strengthValue.textContent = strengthInput.value;
    });

    // Pre-insert the selected LoRA's trigger word into the prompt (§4.2b
    // "prompt box that pre-inserts the trigger token when known") -- additive
    // only: it never overwrites what the user already typed, and never
    // duplicates a trigger that's already present.
    function applyTriggerToPrompt(trigger) {
      if (!trigger) {
        return;
      }
      const current = promptInput.value;
      if (current.includes(trigger)) {
        return;
      }
      promptInput.value = current ? `${trigger}, ${current}` : `${trigger}, `;
    }

    let lorasLoaded = false;
    // `force` re-fetches even if already loaded (after training completes, or
    // after an upload); `selectId` selects that entry once the list repopulates
    // (and pre-fills its trigger, exactly like picking it by hand would).
    function refreshLoras({ force = false, selectId = null } = {}) {
      if (lorasLoaded && !force) {
        return Promise.resolve();
      }
      lorasLoaded = true;
      return imageStudioApi
        .listLoras()
        .then((result) => {
          const loras = result.loras || [];
          loraSelect.innerHTML = "";
          const noneOption = document.createElement("option");
          noneOption.value = "";
          noneOption.textContent = loras.length ? NO_LORA_OPTION_LABEL : "No trained LoRAs yet";
          loraSelect.appendChild(noneOption);
          loras.forEach((lora) => {
            const option = document.createElement("option");
            option.value = lora.id;
            option.textContent = lora.label;
            option.dataset.trigger = lora.trigger_word || "";
            loraSelect.appendChild(option);
          });
          if (selectId) {
            loraSelect.value = selectId;
          }
          const selected = loraSelect.selectedOptions[0];
          applyTriggerToPrompt(selected ? selected.dataset.trigger : "");
        })
        .catch((err) => console.error("image_studio: could not load LoRAs", err));
    }
    subPills.addEventListener("studio-pill-change", (event) => {
      if (event.detail.value === "infer") {
        refreshLoras();
      }
    });
    if (subPills.dataset.value === "infer") {
      refreshLoras();
    }

    loraSelect.addEventListener("change", () => {
      const selected = loraSelect.selectedOptions[0];
      applyTriggerToPrompt(selected ? selected.dataset.trigger : "");
    });

    // -- upload an external LoRA (§4.4 "...or upload a LoRA and generate") ----

    const uploadFileInput = document.getElementById("subject-lora-file");
    const uploadLabelInput = document.getElementById("subject-lora-upload-label");
    const uploadTriggerInput = document.getElementById("subject-lora-upload-trigger");
    const uploadSubmit = document.getElementById("subject-lora-upload-submit");
    const uploadError = document.getElementById("subject-lora-upload-error");
    const uploadStatus = document.getElementById("subject-lora-upload-status");

    uploadSubmit.addEventListener("click", async () => {
      uploadError.hidden = true;
      uploadStatus.hidden = true;
      const file = uploadFileInput.files && uploadFileInput.files[0];
      if (!file) {
        uploadError.textContent = "Choose a .safetensors file first.";
        uploadError.hidden = false;
        return;
      }
      uploadSubmit.disabled = true;
      try {
        const entry = await imageStudioApi.uploadLora(file, {
          label: uploadLabelInput.value.trim(),
          trigger_word: uploadTriggerInput.value.trim(),
        });
        await refreshLoras({ force: true, selectId: entry.id });
        uploadStatus.textContent = `Uploaded "${entry.label}" — selected below.`;
        uploadStatus.hidden = false;
        uploadFileInput.value = "";
        uploadLabelInput.value = "";
        uploadTriggerInput.value = "";
      } catch (err) {
        uploadError.textContent = err.message;
        uploadError.hidden = false;
      } finally {
        uploadSubmit.disabled = false;
      }
    });

    inferForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      inferError.hidden = true;
      const prompt = promptInput.value.trim();
      if (!prompt) {
        return;
      }
      inferSubmit.disabled = true;
      showJobError("subject-infer", null);
      try {
        const job = await imageStudioApi.subjectInfer({
          lora_id: loraSelect.value || null,
          prompt: prompt,
          strength: Number(strengthInput.value),
        });
        pollJob(
          "subject-infer",
          job.id,
          {
            progressId: "subject-infer-job-progress",
            phaseId: "subject-infer-phase",
            fillId: "subject-infer-progress-fill",
          },
          (finished) => {
            renderResultsGrid("subject", finished.images, {});
            inferSubmit.disabled = false;
          },
          (message) => {
            showJobError("subject-infer", message);
            inferSubmit.disabled = false;
          }
        );
      } catch (err) {
        inferError.textContent = err.message;
        inferError.hidden = false;
        inferSubmit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Face Swap -- ReActor swap + PuLID-Flux child-face novelty.
  // -------------------------------------------------------------------------

  function wireFaceSwap() {
    const pills = document.getElementById("faceswap-submode-pills");
    if (!pills) {
      return;
    }
    const errorEl = document.getElementById("faceswap-error");
    const swapForm = document.getElementById("faceswap-swap-form");
    const childForm = document.getElementById("faceswap-childface-form");
    const ageInput = document.getElementById("childface-age");
    const ageValue = document.getElementById("childface-age-value");

    ageInput.addEventListener("input", () => {
      ageValue.textContent = ageInput.value;
    });

    swapForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const source = slotImages("faceswap-source")[0];
      const target = slotImages("faceswap-target")[0];
      if (!source || !target) {
        errorEl.textContent = "Upload both a source face and a target image.";
        errorEl.hidden = false;
        return;
      }
      const submit = document.getElementById("faceswap-swap-submit");
      submit.disabled = true;
      showJobError("faceswap", null);
      try {
        const job = await imageStudioApi.faceswap({ source_image: source, target_image: target });
        pollJob(
          // A distinct key per sub-form (not the shared "faceswap" results
          // pane) -- switching sub-tabs mid-flight must not orphan the OTHER
          // form's submit button in its disabled state.
          "faceswap-swap",
          job.id,
          { progressId: "faceswap-progress", phaseId: "faceswap-phase", fillId: "faceswap-progress-fill" },
          (finished) => {
            renderResultsGrid("faceswap", finished.images, { primarySlot: "faceswap-target" });
            submit.disabled = false;
          },
          (message) => {
            showJobError("faceswap", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });

    childForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const parentA = slotImages("childface-a")[0];
      const parentB = slotImages("childface-b")[0];
      if (!parentA || !parentB) {
        errorEl.textContent = "Upload both parents' photos.";
        errorEl.hidden = false;
        return;
      }
      const submit = document.getElementById("faceswap-childface-submit");
      submit.disabled = true;
      showJobError("faceswap", null);
      try {
        const job = await imageStudioApi.childface({
          parent_a_image: parentA,
          parent_b_image: parentB,
          age: Number(ageInput.value),
        });
        pollJob(
          "faceswap-childface",
          job.id,
          { progressId: "faceswap-progress", phaseId: "faceswap-phase", fillId: "faceswap-progress-fill" },
          (finished) => {
            renderResultsGrid("faceswap", finished.images, {});
            submit.disabled = false;
          },
          (message) => {
            showJobError("faceswap", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Virtual Staging -- structure extraction (Task 3.1). Upload a room photo ->
  // the line (MLSD/lineart) + depth control maps that lock geometry, shown in a
  // collapsible "structure" preview. Cached per upload, so a repeat extraction
  // of the same photo returns instantly (from_cache) with no preprocessing.
  // -------------------------------------------------------------------------

  function renderStructurePreview(job) {
    const images = job.images || [];
    const meta = (job.meta && job.meta.structure) || {};
    const details = document.getElementById("staging-structure");
    const empty = document.getElementById("staging-empty");
    const lineImg = document.getElementById("staging-line-img");
    const depthImg = document.getElementById("staging-depth-img");
    // images[0] = line, images[1] = depth (the service's fixed order). Use
    // .onclick (not addEventListener) so a re-extraction replaces the handler
    // instead of stacking one per run.
    if (images[0]) {
      lineImg.src = images[0].data_url;
      lineImg.onclick = () => openLightbox(images[0].data_url);
    }
    if (images[1]) {
      depthImg.src = images[1].data_url;
      depthImg.onclick = () => openLightbox(images[1].data_url);
    }
    const lineTag = document.getElementById("staging-line-tag");
    if (lineTag) {
      lineTag.textContent = meta.line_preprocessor
        ? `(${meta.line_preprocessor})`
        : "";
    }
    const metaEl = document.getElementById("staging-structure-meta");
    if (metaEl) {
      const bits = [];
      if (meta.working_width && meta.working_height) {
        bits.push(`${meta.working_width}×${meta.working_height}`);
      }
      if (meta.orientation) {
        bits.push(meta.orientation);
      }
      if (job.meta && job.meta.from_cache) {
        bits.push("reused from cache — no preprocessing");
      }
      metaEl.textContent = bits.length ? `— ${bits.join(" · ")}` : "";
    }
    if (details) {
      details.hidden = false;
      details.open = true;
    }
    if (empty) {
      empty.hidden = true;
    }
  }

  // Populate the style / room / palette selects + the exterior aspect
  // checkboxes from GET /staging/presets (once, on first init). The prompt
  // fragments stay server-side; the UI only shows labels.
  async function loadStagingPresets() {
    const styleSel = document.getElementById("staging-style");
    if (!styleSel) {
      return;
    }
    let presets;
    try {
      presets = await imageStudioApi.stagingPresets();
    } catch (err) {
      return; // leave the empty selects; the submit will still validate server-side
    }
    function fill(sel, entries, selected) {
      sel.innerHTML = "";
      Object.keys(entries).forEach((key) => {
        const opt = document.createElement("option");
        opt.value = key;
        const entry = entries[key];
        opt.textContent = typeof entry === "string" ? entry : entry.label || key;
        if (key === selected) {
          opt.selected = true;
        }
        sel.appendChild(opt);
      });
    }
    fill(styleSel, presets.styles || {}, presets.default_style);
    fill(document.getElementById("staging-room"), presets.rooms || {}, presets.default_room);
    fill(document.getElementById("staging-palette"), presets.palettes || {}, presets.default_palette);
    // Place My Furniture (Task 3.3): the placement picker + the default object.
    const placementSel = document.getElementById("place-placement");
    if (placementSel) {
      fill(placementSel, presets.placements || {}, presets.default_placement);
    }
    const objectInput = document.getElementById("place-object");
    if (objectInput && presets.default_object && !objectInput.placeholder) {
      objectInput.placeholder = "e.g. " + presets.default_object;
    }
    const aspectsEl = document.getElementById("staging-aspects");
    if (aspectsEl) {
      aspectsEl.innerHTML = "";
      const on = new Set(presets.default_exterior_aspects || []);
      Object.keys(presets.exterior_aspects || {}).forEach((key) => {
        const label = document.createElement("label");
        label.className = "studio-checkbox";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.value = key;
        cb.checked = on.has(key);
        cb.dataset.stagingAspect = "1";
        label.appendChild(cb);
        label.appendChild(document.createTextNode(" " + (presets.exterior_aspects[key] || key)));
        aspectsEl.appendChild(label);
      });
    }
    const d = presets.defaults || {};
    if (d.structure_fidelity !== undefined) {
      setSlider("staging-fidelity", d.structure_fidelity);
    }
    if (d.creativity !== undefined) {
      setSlider("staging-creativity", d.creativity);
    }
    // Multi-view (Task 3.4): the honest-limit copy (one server-side source of
    // truth), the angle-count range/default, and the sweep capability gate.
    applyMultiviewPresets(presets.multiview || {});
  }

  // The sweep is gated on this: cached from /presets (or /sweep/capability) so
  // the button is disabled + explained when Wan2.2 isn't installed yet.
  let sweepCapable = false;

  function applyMultiviewPresets(mv) {
    const limitEl = document.getElementById("staging-multiview-limit");
    if (limitEl && mv.honest_limit) {
      limitEl.textContent = mv.honest_limit;
    }
    const countInput = document.getElementById("staging-angle-count");
    if (countInput) {
      if (mv.max_angles) {
        countInput.max = String(mv.max_angles);
      }
      if (mv.default_angles) {
        setSlider("staging-angle-count", mv.default_angles);
      }
    }
    applySweepCapability(mv.sweep || null);
  }

  // Enable/disable the "Generate sweep" button by capability, with an honest note
  // when it's gated (Wan2.2 not installed yet -> "lands with Phase 7").
  function applySweepCapability(cap) {
    const btn = document.getElementById("staging-sweep-btn");
    const note = document.getElementById("staging-sweep-note");
    sweepCapable = !!(cap && cap.available);
    if (btn) {
      btn.disabled = !sweepCapable;
      btn.title = cap && cap.reason ? cap.reason : "";
    }
    if (note) {
      // Only surface the reason when the button is GATED (unavailable); when it's
      // available the button speaks for itself.
      note.textContent = sweepCapable ? "" : (cap && cap.reason ? cap.reason : "");
    }
  }

  function setSlider(id, value) {
    const input = document.getElementById(id);
    const label = document.getElementById(`${id}-value`);
    if (input) {
      input.value = value;
    }
    if (label) {
      label.textContent = Number(value).toFixed(2);
    }
  }

  function wireStaging() {
    const form = document.getElementById("staging-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("staging-submit");
    const placeSubmit = document.getElementById("staging-place-submit");
    const previewBtn = document.getElementById("staging-preview-structure");
    const refineBtn = document.getElementById("staging-refine");
    const errorEl = document.getElementById("staging-error");
    const modePills = document.getElementById("staging-mode-pills");

    loadStagingPresets();

    // Live slider value read-outs.
    ["staging-fidelity", "staging-creativity"].forEach((id) => {
      const input = document.getElementById(id);
      const label = document.getElementById(`${id}-value`);
      if (input && label) {
        input.addEventListener("input", () => {
          label.textContent = Number(input.value).toFixed(2);
        });
      }
    });

    function activeMode() {
      return (modePills && modePills.dataset.value) || "furnish";
    }

    // -- Place My Furniture (Task 3.3): the mask-brush canvas over the room
    // photo. Reuses frontend/js/mask_brush.js (Task 2.4) exactly like Edit/Try-On.
    const placeBrushSize = document.getElementById("place-brush-size");
    const placeBrushSizeValue = document.getElementById("place-brush-size-value");
    const placeMaskClear = document.getElementById("place-mask-clear");
    const placeMaskHint = document.getElementById("place-mask-hint");
    const placeMaskBrush =
      global.OfflineAI && global.OfflineAI.createMaskBrush
        ? global.OfflineAI.createMaskBrush({
            stage: "place-mask-stage",
            brushSize: Number(placeBrushSize && placeBrushSize.value) || 40,
          })
        : null;
    if (placeBrushSize) {
      placeBrushSize.addEventListener("input", () => {
        if (placeBrushSizeValue) {
          placeBrushSizeValue.textContent = placeBrushSize.value;
        }
        if (placeMaskBrush) {
          placeMaskBrush.setBrushSize(Number(placeBrushSize.value));
        }
      });
    }
    if (placeMaskClear && placeMaskBrush) {
      placeMaskClear.addEventListener("click", () => placeMaskBrush.clear());
    }
    // Keep the mask brush in sync with the shared room-photo upload slot.
    function syncPlaceRoom() {
      const room = slotImages("staging-image")[0] || null;
      if (placeMaskBrush) {
        placeMaskBrush.setImage(room);
      }
      if (placeMaskHint) {
        placeMaskHint.hidden = !!room;
      }
    }
    document.addEventListener("studio-slot-change", (event) => {
      if (event.detail && event.detail.slotId === "staging-image") {
        syncPlaceRoom();
      }
    });
    // When the user switches TO the place pill, show the room in the brush.
    if (modePills) {
      modePills.addEventListener("studio-pill-change", (event) => {
        if (event.detail && event.detail.value === "place") {
          syncPlaceRoom();
        }
        // Relabel "Refine again" -> "Regenerate placement" in place mode.
        if (refineBtn) {
          refineBtn.textContent =
            (event.detail && event.detail.value) === "place" ? "Regenerate placement" : "Refine again";
        }
      });
    }

    // Read the whole staging form into the request payload the endpoint takes.
    function collectPayload() {
      const aspects = Array.from(
        document.querySelectorAll('#staging-aspects input[data-staging-aspect]:checked')
      ).map((cb) => cb.value);
      const reference = slotImages("staging-reference")[0];
      const payload = {
        image: slotImages("staging-image")[0],
        style: document.getElementById("staging-style").value || undefined,
        room: document.getElementById("staging-room").value || undefined,
        palette: document.getElementById("staging-palette").value || undefined,
        exterior_aspects: aspects,
        structure_fidelity: Number(document.getElementById("staging-fidelity").value),
        creativity: Number(document.getElementById("staging-creativity").value),
        line_preprocessor: document.getElementById("staging-line-preprocessor").value,
      };
      if (reference) {
        payload.reference = reference;
      }
      return payload;
    }

    // The Place-My-Furniture payload (Task 3.3): the room photo, the brushed
    // mask, the furniture image, and the object/placement. No seed pinned, so
    // "Regenerate placement" gives a fresh variation each time.
    function collectPlacePayload() {
      const object = (document.getElementById("place-object") || {}).value || "";
      const placementSel = document.getElementById("place-placement");
      return {
        image: slotImages("staging-image")[0],
        mask: placeMaskBrush ? placeMaskBrush.exportMask() : null,
        furniture: slotImages("place-furniture")[0],
        object: object.trim() || undefined,
        placement: placementSel ? placementSel.value : undefined,
        line_preprocessor: document.getElementById("staging-line-preprocessor").value,
      };
    }

    // The staging job and the structure-preview job share the same pollJob key
    // ("staging" -- one progress bar), so starting one supersedes the other's
    // poll and its terminal callback never fires. Gate ALL three action buttons
    // through one busy flag so whichever poll DOES complete re-enables the whole
    // pane -- no button can get stuck disabled by a superseded poll.
    function setBusy(busy) {
      submit.disabled = busy;
      if (placeSubmit) {
        placeSubmit.disabled = busy;
      }
      if (refineBtn) {
        // Refine has nothing to repeat until the first stage; keep it disabled
        // while busy, and only enable it once there's a lastStaging to repeat.
        refineBtn.disabled = busy || !lastStaging;
      }
      if (previewBtn) {
        previewBtn.disabled = busy;
      }
      // Multi-view (Task 3.4): the angles/sweep buttons act on a staged result, so
      // they're only enabled once one exists AND nothing else is running (one job
      // at a time). The sweep also needs the capability gate.
      const anglesBtn = document.getElementById("staging-angles-btn");
      const sweepBtn = document.getElementById("staging-sweep-btn");
      if (anglesBtn) {
        anglesBtn.disabled = busy || !lastStagedResult;
      }
      if (sweepBtn) {
        sweepBtn.disabled = busy || !lastStagedResult || !sweepCapable;
      }
      // Finishing loop (Task 3.5): touch-up / upscale act on the current result;
      // undo needs at least one finishing step already applied (a non-empty stack).
      const touchupBtn = document.getElementById("staging-touchup-btn");
      const touchupApplyBtn = document.getElementById("staging-touchup-apply");
      const upscaleBtn = document.getElementById("staging-upscale-btn");
      if (touchupBtn) {
        touchupBtn.disabled = busy || !lastStagedResult;
      }
      if (touchupApplyBtn) {
        touchupApplyBtn.disabled = busy;
      }
      if (upscaleBtn) {
        upscaleBtn.disabled = busy || !lastStagedResult;
      }
      if (busy) {
        const undoBtn = document.getElementById("staging-undo-btn");
        if (undoBtn) {
          undoBtn.disabled = true;
        }
      } else {
        updateUndoButton();
      }
    }

    // Submit a furnish/restyle/exterior job, poll it, and render the before/
    // after + the refine controls + the structure preview on completion.
    function runStaging(mode, payload) {
      setBusy(true);
      showJobError("staging", null);
      const before = payload.image;
      imageStudioApi
        .staging(mode, payload)
        .then((job) => {
          pollJob(
            "staging",
            job.id,
            { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
            (finished) => {
              setBusy(false);
              renderStaged(finished, before);
            },
            (message) => {
              showJobError("staging", message);
              setBusy(false);
            }
          );
        })
        .catch((err) => {
          errorEl.textContent = err.message;
          errorEl.hidden = false;
          setBusy(false);
        });
    }

    // Submit a Place-My-Furniture job (Task 3.3), poll it, and render the
    // before/after (original room vs the composited placement) + the refine
    // controls on completion. Reuses the shared before/after + actions pane.
    function runPlace(payload) {
      setBusy(true);
      showJobError("staging", null);
      const before = payload.image;
      imageStudioApi
        .placeFurniture(payload)
        .then((job) => {
          pollJob(
            "staging",
            job.id,
            { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
            (finished) => {
              setBusy(false);
              renderStaged(finished, before);
            },
            (message) => {
              showJobError("staging", message);
              setBusy(false);
            }
          );
        })
        .catch((err) => {
          errorEl.textContent = err.message;
          errorEl.hidden = false;
          setBusy(false);
        });
    }

    // Read the active mode's payload, validate the mode-specific required inputs,
    // and dispatch to the right runner. Shared by Submit + Refine/Regenerate.
    function startActive() {
      const mode = activeMode();
      if (mode === "place") {
        const payload = collectPlacePayload();
        if (!payload.image) {
          errorEl.textContent = "Upload a room photo first.";
          errorEl.hidden = false;
          return false;
        }
        if (!payload.furniture) {
          errorEl.textContent = "Upload the furniture piece to place.";
          errorEl.hidden = false;
          return false;
        }
        if (!payload.mask) {
          errorEl.textContent = "Brush the region where the furniture should go.";
          errorEl.hidden = false;
          return false;
        }
        lastStaging = { mode: "place", payload: payload };
        runPlace(payload);
        return true;
      }
      const payload = collectPayload();
      if (!payload.image) {
        errorEl.textContent = "Upload a photo first.";
        errorEl.hidden = false;
        return false;
      }
      lastStaging = { mode: mode, payload: payload };
      runStaging(mode, payload);
      return true;
    }

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      startActive();
    });

    // "Refine again" (furnish/restyle/exterior) / "Regenerate placement" (place)
    // -- re-run the last submission (a fresh seed, so a new variation) with NO
    // reload: the control base stays resident and the structure maps are reused
    // from cache. For place, re-collecting picks up any mask edits ("adjust mask").
    if (refineBtn) {
      refineBtn.addEventListener("click", () => {
        if (!lastStaging) {
          return;
        }
        errorEl.hidden = true;
        if (lastStaging.mode === "place") {
          // Re-collect so an edited mask / object is picked up ("adjust mask").
          const payload = collectPlacePayload();
          if (!payload.image || !payload.furniture || !payload.mask) {
            // Fall back to the last known-good place payload.
            runPlace(lastStaging.payload);
          } else {
            lastStaging = { mode: "place", payload: payload };
            runPlace(payload);
          }
        } else {
          runStaging(lastStaging.mode, lastStaging.payload);
        }
      });
    }

    // "Preview structure maps" -- run the base-independent structure extraction
    // so the line + depth maps are inspectable before/without staging.
    if (previewBtn) {
      previewBtn.addEventListener("click", () => {
        errorEl.hidden = true;
        const image = slotImages("staging-image")[0];
        if (!image) {
          errorEl.textContent = "Upload a photo first.";
          errorEl.hidden = false;
          return;
        }
        setBusy(true);
        showJobError("staging", null);
        imageStudioApi
          .stagingStructure({
            image: image,
            line_preprocessor: document.getElementById("staging-line-preprocessor").value,
          })
          .then((job) => {
            pollJob(
              "staging",
              job.id,
              { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
              (finished) => {
                renderStructurePreview(finished);
                setBusy(false);
              },
              (message) => {
                showJobError("staging", message);
                setBusy(false);
              }
            );
          })
          .catch((err) => {
            errorEl.textContent = err.message;
            errorEl.hidden = false;
            setBusy(false);
          });
      });
    }

    // -- Multi-view (Task 3.4): consistent angles + optional sweep -------------
    const angleCount = document.getElementById("staging-angle-count");
    const angleCountValue = document.getElementById("staging-angle-count-value");
    if (angleCount && angleCountValue) {
      angleCount.addEventListener("input", () => {
        angleCountValue.textContent = angleCount.value;
      });
    }
    const mvError = document.getElementById("staging-multiview-error");
    function showMvError(message) {
      if (!mvError) {
        return;
      }
      mvError.textContent = message || "";
      mvError.hidden = !message;
    }

    // "Generate angles": re-render the staged still from N alternate viewpoints,
    // locking the staging seed/style/LoRAs (carried on the staged job's meta) so
    // the angles read as the same room. Reuses the shared "staging" progress bar.
    const anglesBtn = document.getElementById("staging-angles-btn");
    if (anglesBtn) {
      anglesBtn.addEventListener("click", () => {
        if (!lastStagedResult) {
          return;
        }
        showMvError(null);
        const payload = { image: lastStagedResult.image };
        const count = Number(angleCount && angleCount.value) || undefined;
        if (count) {
          payload.angles = count;
        }
        // Lock the staging selections that produced the still (from its meta), so
        // the re-render keeps the same style + seed. Absent for a placement result
        // -> the server defaults, and img2img from the still still anchors it.
        const s = lastStagedResult.staging || {};
        ["style", "room", "palette", "lora", "seed"].forEach((k) => {
          if (s[k] !== undefined && s[k] !== null) {
            payload[k] = s[k];
          }
        });
        payload.line_preprocessor = document.getElementById("staging-line-preprocessor").value;
        setBusy(true);
        showJobError("staging", null);
        imageStudioApi
          .multiview(payload)
          .then((job) => {
            pollJob(
              "staging",
              job.id,
              { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
              (finished) => {
                setBusy(false);
                renderAngles(finished);
              },
              (message) => {
                showMvError(message);
                setBusy(false);
              }
            );
          })
          .catch((err) => {
            showMvError(err.message);
            setBusy(false);
          });
      });
    }

    // "Generate sweep": the optional Wan2.2 camera-sweep clip. The button is gated
    // by capability (disabled + explained when Wan isn't installed yet); a direct
    // call still 409s, surfaced here as a readable note rather than a crash.
    const sweepBtn = document.getElementById("staging-sweep-btn");
    if (sweepBtn) {
      sweepBtn.addEventListener("click", () => {
        if (!lastStagedResult || !sweepCapable) {
          return;
        }
        showMvError(null);
        setBusy(true);
        showJobError("staging", null);
        imageStudioApi
          .sweep({ image: lastStagedResult.image })
          .then((job) => {
            pollJob(
              "staging",
              job.id,
              { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
              (finished) => {
                setBusy(false);
                renderSweep(finished);
              },
              (message) => {
                showMvError(message);
                setBusy(false);
              }
            );
          })
          .catch((err) => {
            // A 409 (gated) or any error -> show the reason, keep the pane usable.
            showMvError(err.message);
            setBusy(false);
          });
      });
    }

    // -- Refine + upscale finishing loop (Task 3.5) -----------------------------
    // "Touch up" reopens the Task-2.4 mask-brush inpaint on the CURRENT result
    // (whatever the pane shows right now -- freshly staged, refined, or already
    // touched-up/upscaled), on the Fill GGUF Q5_K_S base (staying in the
    // control-heavy format). "Upscale" runs Task 2.4's base-independent
    // Real-ESRGAN recipe on the current result (the Flux base is unloaded first
    // server-side). Both outputs become the pane's new "current result" via
    // applyFinishingResult, which pushes onto the undo stack defined above.

    const touchupPanel = document.getElementById("staging-touchup");
    const touchupBtn = document.getElementById("staging-touchup-btn");
    const touchupApplyBtn = document.getElementById("staging-touchup-apply");
    const touchupCancelBtn = document.getElementById("staging-touchup-cancel");
    const touchupErrorEl = document.getElementById("staging-touchup-error");
    const touchupPromptEl = document.getElementById("staging-touchup-prompt");
    const touchupBrushSize = document.getElementById("staging-touchup-brush-size");
    const touchupBrushSizeValue = document.getElementById("staging-touchup-brush-size-value");
    const touchupMaskClear = document.getElementById("staging-touchup-clear");

    // Reuses frontend/js/mask_brush.js exactly like Edit/Try-On/Place -- the
    // brush canvas is seeded with the CURRENT result (lastStagedResult.image),
    // not the original upload, when "Touch up" is opened.
    const touchupMaskBrush =
      global.OfflineAI && global.OfflineAI.createMaskBrush
        ? global.OfflineAI.createMaskBrush({
            stage: "staging-touchup-stage",
            brushSize: Number(touchupBrushSize && touchupBrushSize.value) || 32,
          })
        : null;

    function showTouchupError(message) {
      if (touchupErrorEl) {
        touchupErrorEl.textContent = message || "";
        touchupErrorEl.hidden = !message;
      }
    }

    if (touchupBrushSize) {
      touchupBrushSize.addEventListener("input", () => {
        if (touchupBrushSizeValue) {
          touchupBrushSizeValue.textContent = touchupBrushSize.value;
        }
        if (touchupMaskBrush) {
          touchupMaskBrush.setBrushSize(Number(touchupBrushSize.value));
        }
      });
    }
    if (touchupMaskClear && touchupMaskBrush) {
      touchupMaskClear.addEventListener("click", () => touchupMaskBrush.clear());
    }

    if (touchupBtn) {
      touchupBtn.addEventListener("click", () => {
        if (!lastStagedResult || !touchupPanel) {
          return;
        }
        if (touchupMaskBrush) {
          touchupMaskBrush.setImage(lastStagedResult.image);
        }
        showTouchupError(null);
        touchupPanel.hidden = false;
      });
    }
    // Cancel stays clickable even while an "Apply touch-up" request is in
    // flight (setBusy doesn't disable it -- the panel must always be
    // dismissable). Bumping this token invalidates that request's eventual
    // completion callback below, so a job that finishes AFTER the user
    // cancelled is never silently applied as the pane's new current result.
    let touchupRequestToken = 0;
    if (touchupCancelBtn) {
      touchupCancelBtn.addEventListener("click", () => {
        touchupRequestToken += 1;
        if (touchupPanel) {
          touchupPanel.hidden = true;
        }
        if (touchupMaskBrush) {
          touchupMaskBrush.clear();
        }
        showTouchupError(null);
      });
    }
    if (touchupApplyBtn) {
      touchupApplyBtn.addEventListener("click", () => {
        if (!lastStagedResult) {
          return;
        }
        const mask = touchupMaskBrush ? touchupMaskBrush.exportMask() : null;
        if (!mask) {
          showTouchupError("Paint the area to fix first.");
          return;
        }
        showTouchupError(null);
        const before = lastStagedResult.image;
        const myToken = ++touchupRequestToken;
        setBusy(true);
        showJobError("staging", null);
        imageStudioApi
          .stagingTouchUp({
            image: before,
            mask: mask,
            prompt: touchupPromptEl ? touchupPromptEl.value : "",
          })
          .then((job) => {
            pollJob(
              "staging",
              job.id,
              { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
              (finished) => {
                setBusy(false);
                if (myToken !== touchupRequestToken) {
                  return; // cancelled while in flight -- don't apply it
                }
                if (finished.images[0]) {
                  // applyFinishingResult also closes the touch-up panel (a
                  // successful apply always starts the next one fresh).
                  applyFinishingResult(finished.images[0], before, finishingNote(finished.meta || {}));
                }
                if (touchupMaskBrush) {
                  touchupMaskBrush.clear();
                }
              },
              (message) => {
                setBusy(false);
                if (myToken !== touchupRequestToken) {
                  return;
                }
                showJobError("staging", message);
              }
            );
          })
          .catch((err) => {
            setBusy(false);
            if (myToken !== touchupRequestToken) {
              return;
            }
            showJobError("staging", err.message);
          });
      });
    }

    // "Upscale": Task 2.4's Real-ESRGAN recipe on the current result, 2x/4x.
    const upscaleBtn = document.getElementById("staging-upscale-btn");
    const upscaleFactorEl = document.getElementById("staging-upscale-factor");
    if (upscaleBtn) {
      upscaleBtn.addEventListener("click", () => {
        if (!lastStagedResult) {
          return;
        }
        const before = lastStagedResult.image;
        setBusy(true);
        showJobError("staging", null);
        imageStudioApi
          .stagingUpscale({
            image: before,
            scale: Number((upscaleFactorEl && upscaleFactorEl.value) || 2),
          })
          .then((job) => {
            pollJob(
              "staging",
              job.id,
              { progressId: "staging-progress", phaseId: "staging-phase", fillId: "staging-progress-fill" },
              (finished) => {
                setBusy(false);
                if (finished.images[0]) {
                  applyFinishingResult(finished.images[0], before, finishingNote(finished.meta || {}));
                }
              },
              (message) => {
                showJobError("staging", message);
                setBusy(false);
              }
            );
          })
          .catch((err) => {
            showJobError("staging", err.message);
            setBusy(false);
          });
      });
    }

    // "Undo": pop the finishing-loop stack (no request -- just restore the
    // prior "current result" + VRAM note that was pushed before the last
    // touch-up/upscale).
    const undoBtn = document.getElementById("staging-undo-btn");
    if (undoBtn) {
      undoBtn.addEventListener("click", () => {
        if (!undoStack.length || !lastStagedResult) {
          return;
        }
        const before = lastStagedResult.image;
        const restored = undoStack.pop();
        setCurrentResult(restored.image, before, undefined, restored.note);
        updateUndoButton();
      });
    }

    // Initial button state: nothing to "refine" until the first stage.
    setBusy(false);
  }

  // The last staging submission, so "Refine again" can repeat it verbatim.
  let lastStaging = null;
  // The last completed staged RESULT (image + its locked staging selections), so
  // "Generate angles" / "Generate sweep" (Task 3.4) act on it with the seed/style
  // locked. Set by renderStaged; cleared implies the multi-view controls stay off.
  let lastStagedResult = null;

  // The finishing-loop (Task 3.5) undo stack: every PRIOR "current result"
  // image, oldest first, pushed right before a touch-up/upscale replaces it
  // ("Undo" == pop). `lastStagedResult.image` above is the ONE source of truth
  // for "the current result" throughout the pane (multiview/sweep/refine and
  // the finishing loop all read it); this stack only ever holds what it used
  // to be. Session-held (plain in-memory pane state) -- gone the moment the
  // page is left/reloaded, the same "wiped on exit" lifecycle every other
  // Image Studio result already has. A fresh base result (a new Stage/Place/
  // "Refine again") clears it -- see renderStaged below.
  let undoStack = [];

  // Enable/disable "Undo" by whether there is a prior result to step back to.
  function updateUndoButton() {
    const undoBtn = document.getElementById("staging-undo-btn");
    if (undoBtn) {
      undoBtn.disabled = undoStack.length === 0;
    }
  }

  // Hide the multi-view angle strip / sweep clip / their error banner -- shared
  // by renderStaged (a fresh base result) and setCurrentResult (a finishing
  // step): both invalidate whatever angles/sweep were generated from whatever
  // the pane was showing before, so stale thumbnails don't silently keep
  // describing an image no longer on screen.
  function hideMultiviewArtifacts() {
    const anglesWrap = document.getElementById("staging-angles");
    if (anglesWrap) {
      anglesWrap.hidden = true;
    }
    const sweepFig = document.getElementById("staging-sweep-figure");
    if (sweepFig) {
      sweepFig.hidden = true;
    }
    const mvErr = document.getElementById("staging-multiview-error");
    if (mvErr) {
      mvErr.hidden = true;
    }
  }

  // Make `dataUrl` the pane's "current result": update lastStagedResult (so
  // multiview/sweep/further touch-ups/upscales act on it), the before/after
  // view, the download link, and the VRAM/recipe note (`note`, undefined ->
  // leave it as-is). Also invalidates artifacts generated from whatever the
  // PRIOR current result was (they were the case as of that JOB, not this
  // one): the angle strip / sweep clip, and an open touch-up panel (its mask
  // is painted against a now-stale canvas -- "Touch up" reseeds fresh on
  // reopen). Shared by applyFinishingResult and Undo so there is exactly one
  // place that does all of this.
  function setCurrentResult(dataUrl, beforeUrl, filename, note) {
    if (lastStagedResult) {
      lastStagedResult.image = dataUrl;
    }
    showBeforeAfter("staging", beforeUrl || dataUrl, dataUrl);
    const download = document.getElementById("staging-download");
    if (download) {
      download.href = dataUrl;
      download.download = filename || "staged.png";
    }
    if (note !== undefined) {
      const vramNote = document.getElementById("staging-vram-note");
      if (vramNote) {
        vramNote.textContent = note;
      }
    }
    hideMultiviewArtifacts();
    const touchupPanel = document.getElementById("staging-touchup");
    if (touchupPanel) {
      touchupPanel.hidden = true;
    }
  }

  // A short "base · VRAM" note from a touch-up/upscale job's meta, mirroring
  // the bits renderStaged already surfaces for a fresh stage/place result.
  // Touch-up sets `est_peak_vram_gb` (finishing.run_touch_up's own estimate);
  // upscale (composed via image_studio.service._run_edit_workflow) only sets
  // `est_vram_gb` -- fall back to that so both actions get a VRAM figure.
  function finishingNote(meta) {
    const bits = [];
    if (meta.base) {
      bits.push(`base ${meta.base}`);
    }
    if (meta.downgraded) {
      bits.push("Q4_K_M fallback");
    }
    // Upscale's `base` is already the descriptive "Real-ESRGAN (base-independent)"
    // label (image_studio.service._build_upscale_plan's base_label) -- only add
    // this bit when `base` doesn't already say so, so the note doesn't repeat
    // "independent" twice back-to-back.
    if (meta.base_independent && !/independent/i.test(meta.base || "")) {
      bits.push("Flux base not loaded");
    }
    const vram = typeof meta.est_peak_vram_gb === "number" ? meta.est_peak_vram_gb
      : typeof meta.est_vram_gb === "number" ? meta.est_vram_gb : null;
    if (vram !== null) {
      bits.push(`~${vram.toFixed(1)}GB peak (< 16GB)`);
    }
    return bits.join(" · ");
  }

  // Record a completed touch-up/upscale job's single result image as the
  // pane's new "current result": push what it (and its VRAM note) used to be
  // onto the undo stack, then hand off to setCurrentResult. `image` is the
  // job's ImageResult (data_url + filename); `beforeUrl` is what this
  // finishing step's input was; `note` is this step's own "base · VRAM" text.
  function applyFinishingResult(image, beforeUrl, note) {
    if (lastStagedResult) {
      const vramNote = document.getElementById("staging-vram-note");
      undoStack.push({ image: lastStagedResult.image, note: vramNote ? vramNote.textContent : "" });
    }
    setCurrentResult(image.data_url, beforeUrl, image.filename, note);
    updateUndoButton();
  }

  // Render a completed staging job: the before/after slider (original vs staged),
  // the download link + VRAM note, and (from the job meta) the structure preview.
  function renderStaged(job, beforeUrl) {
    const images = job.images || [];
    const empty = document.getElementById("staging-empty");
    if (empty) {
      empty.hidden = true;
    }
    if (images[0]) {
      showBeforeAfter("staging", beforeUrl || images[0].data_url, images[0].data_url);
      const download = document.getElementById("staging-download");
      if (download) {
        download.href = images[0].data_url;
        download.download = images[0].filename || "staged.png";
      }
    }
    const actions = document.getElementById("staging-actions");
    if (actions) {
      actions.hidden = images.length === 0;
    }
    const note = document.getElementById("staging-vram-note");
    const meta = job.meta || {};
    // Multi-view (Task 3.4): a fresh staged result becomes the subject for
    // "Generate angles" / "Generate sweep". Capture it + its LOCKED staging
    // selections (seed/style/room/palette/lora, carried on furnish/restyle/
    // exterior meta) so the angle re-renders keep the same look; reveal the
    // controls and clear any angles/sweep from a previous result.
    if (images[0]) {
      lastStagedResult = { image: images[0].data_url, staging: meta.staging || null };
      // Task 3.5: a fresh base result (Stage/Place/"Refine again") starts a new
      // finishing-loop history -- prior touch-up/upscale undo steps don't carry over.
      undoStack = [];
      updateUndoButton();
      const touchupPanel = document.getElementById("staging-touchup");
      if (touchupPanel) {
        touchupPanel.hidden = true;
      }
      const mvSection = document.getElementById("staging-multiview");
      if (mvSection) {
        mvSection.hidden = false;
      }
      hideMultiviewArtifacts();
      const anglesBtn = document.getElementById("staging-angles-btn");
      if (anglesBtn) {
        anglesBtn.disabled = false;
      }
      const sweepBtn = document.getElementById("staging-sweep-btn");
      if (sweepBtn) {
        sweepBtn.disabled = !sweepCapable;
      }
    }
    if (note) {
      const bits = [];
      if (meta.place && meta.place.object) {
        bits.push(`placed “${meta.place.object}”`);
      }
      if (meta.base) {
        bits.push(`base ${meta.base}`);
      }
      // What the VLM read from the photos and went into the prompt (furnish /
      // restyle / exterior): the floor kept, and a style reference's look.
      if (meta.staging && meta.staging.floor) {
        bits.push(meta.staging.floor);
      }
      if (meta.staging && meta.staging.reference) {
        bits.push("in the style of the reference");
      }
      if (meta.place && meta.composited) {
        bits.push("rest of the room untouched");
      }
      if (typeof meta.est_peak_vram_gb === "number") {
        bits.push(`~${meta.est_peak_vram_gb.toFixed(1)}GB peak (< 16GB)`);
      }
      note.textContent = bits.join(" · ");
    }
    // The staged job carries the structure maps on its meta, but not as images
    // (those are the staged result). Show the preview only if a prior structure
    // extraction populated it; the "Preview structure maps" button does that.
  }

  // Render a completed multi-view job (Task 3.4): the N extra angles as a
  // thumbnail strip under the staged result. Each reads as the same staged room
  // from a modest shift (the seed/style/LoRA were locked server-side).
  function renderAngles(job) {
    const strip = document.getElementById("staging-angles-strip");
    const wrap = document.getElementById("staging-angles");
    if (!strip || !wrap) {
      return;
    }
    const images = job.images || [];
    const meta = job.meta || {};
    const angles = meta.angles || [];
    strip.innerHTML = "";
    images.forEach((img, index) => {
      const fig = document.createElement("figure");
      fig.className = "studio-angle";
      const el = document.createElement("img");
      el.className = "studio-angle-img";
      el.src = img.data_url;
      el.alt = "Alternate angle of the staged room";
      el.addEventListener("click", () => openLightbox(img.data_url));
      const cap = document.createElement("figcaption");
      cap.className = "studio-note";
      const angle = angles[index] || {};
      cap.textContent = angle.label || `Angle ${index + 1}`;
      fig.appendChild(el);
      fig.appendChild(cap);
      strip.appendChild(fig);
    });
    // A short line noting the consistency guarantee (seed locked) + VRAM.
    const caption = document.getElementById("staging-angles-caption");
    if (caption) {
      const bits = ["The same staged room from each angle — furniture, palette & style held"];
      if (meta.seed_locked) {
        bits.push("seed locked");
      }
      if (typeof meta.est_peak_vram_gb === "number") {
        bits.push(`~${meta.est_peak_vram_gb.toFixed(1)}GB peak (< 16GB)`);
      }
      caption.textContent = bits.join(" · ") + ".";
    }
    wrap.hidden = images.length === 0;
  }

  // Render a completed sweep job (Task 3.4): the short clip. Real Wan produces an
  // mp4 (a <video>); the sandbox preview an animated image (an <img>) -- branch on
  // the result mime. Honest-limit framing stays: a clip, not a walkthrough.
  function renderSweep(job) {
    const fig = document.getElementById("staging-sweep-figure");
    const media = document.getElementById("staging-sweep-media");
    if (!fig || !media) {
      return;
    }
    const clip = (job.images || [])[0];
    media.innerHTML = "";
    if (!clip) {
      fig.hidden = true;
      return;
    }
    const mime = clip.mime || "";
    let node;
    if (mime.indexOf("video/") === 0) {
      node = document.createElement("video");
      node.src = clip.data_url;
      node.controls = true;
      node.autoplay = true;
      node.loop = true;
      node.muted = true;
      node.playsInline = true;
      node.className = "studio-sweep-video";
    } else {
      // Animated webp/gif -- an <img> loops on its own.
      node = document.createElement("img");
      node.src = clip.data_url;
      node.alt = "A short gentle camera sweep of the staged room";
      node.className = "studio-sweep-img";
    }
    media.appendChild(node);
    const dl = document.getElementById("staging-sweep-download");
    if (dl) {
      dl.href = clip.data_url;
      dl.download = clip.filename || "staging_sweep";
      dl.hidden = false;
    }
    fig.hidden = false;
  }

  // -------------------------------------------------------------------------
  // Image-to-3D -- TripoSR: one object photo -> mesh (.glb/.obj) + an
  // interactive turntable rendered by the locally-bundled three.js (Task 4.1).
  // -------------------------------------------------------------------------

  function wireImage3d() {
    const form = document.getElementById("image3d-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("image3d-submit");
    const errorEl = document.getElementById("image3d-error");
    const removeBgEl = document.getElementById("image3d-removebg");
    const resolutionEl = document.getElementById("image3d-resolution");
    const figure = document.getElementById("image3d-figure");
    const viewerEl = document.getElementById("image3d-viewer");
    const actions = document.getElementById("image3d-actions");
    const downloadGlb = document.getElementById("image3d-download-glb");
    const downloadObj = document.getElementById("image3d-download-obj");
    const meshInfo = document.getElementById("image3d-mesh-info");
    const resultLimit = document.getElementById("image3d-result-limit");
    const emptyEl = document.getElementById("image3d-empty");

    let viewer = null;

    function renderMesh(job) {
      const meta = job.meta || {};
      const mesh = meta.mesh || {};
      const info = meta.mesh_info || {};
      const poster = (job.images || [])[0] || null;

      // Wire the downloads (base64 data URLs -- no fetch, offline-safe).
      if (mesh.glb && downloadGlb) {
        downloadGlb.href = mesh.glb.data_url;
        downloadGlb.download = mesh.glb.filename || "model.glb";
      }
      if (mesh.obj && downloadObj) {
        downloadObj.href = mesh.obj.data_url;
        downloadObj.download = mesh.obj.filename || "model.obj";
      }
      if (meshInfo) {
        const bits = [];
        if (info.face_count) {
          bits.push(`${info.face_count.toLocaleString()} triangles`);
        }
        if (info.vertex_count) {
          bits.push(`${info.vertex_count.toLocaleString()} vertices`);
        }
        if (mesh.glb && mesh.glb.bytes) {
          bits.push(`${Math.max(1, Math.round(mesh.glb.bytes / 1024))} KB .glb`);
        }
        meshInfo.textContent = bits.join(" · ");
      }
      if (actions) {
        actions.hidden = false;
      }
      if (resultLimit) {
        resultLimit.hidden = false;
      }
      if (emptyEl) {
        emptyEl.hidden = true;
      }

      // Spin up the interactive turntable from the GLB (in-memory, zero network).
      if (figure) {
        figure.hidden = false;
      }
      if (viewerEl && mesh.glb && global.OfflineAI && global.OfflineAI.createTurntableViewer) {
        if (viewer && viewer.dispose) {
          viewer.dispose();
        }
        viewer = global.OfflineAI.createTurntableViewer({
          container: viewerEl,
          glbDataUrl: mesh.glb.data_url,
          posterUrl: poster ? poster.data_url : null,
        });
      } else if (viewerEl && poster) {
        // No three.js available: show the still poster as a graceful fallback.
        viewerEl.innerHTML = "";
        const img = document.createElement("img");
        img.className = "studio-3d-poster";
        img.src = poster.data_url;
        img.alt = "Rendered preview of the 3D model";
        viewerEl.appendChild(img);
      }
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const image = slotImages("image3d-image")[0];
      if (!image) {
        errorEl.textContent = "Upload a single-object photo first.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("image3d", null);
      try {
        const job = await imageStudioApi.reconstruct3d({
          image: image,
          remove_background: removeBgEl ? removeBgEl.checked : true,
          mc_resolution: resolutionEl ? Number(resolutionEl.value) : undefined,
        });
        pollJob(
          "image3d",
          job.id,
          { progressId: "image3d-progress", phaseId: "image3d-phase", fillId: "image3d-progress-fill" },
          (finished) => {
            renderMesh(finished);
            submit.disabled = false;
          },
          (message) => {
            showJobError("image3d", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------

  // -------------------------------------------------------------------------
  // Virtual Staging look-around tour (2026-12-08): build a 360 view per room
  // (server job), keep the rooms + arrows in this page, view them with
  // lookaround_viewer.js, and export the tour as one offline HTML file.
  // -------------------------------------------------------------------------

  const tour = { title: "Look-around tour", start: null, rooms: [] };
  let tourViewer = null;
  let tourRoomCounter = 0;
  let tourStagedImage = null; // the staged result put in the slot by "Use the current staged result"

  function tourRoom(id) {
    return tour.rooms.find((r) => r.id === id) || null;
  }

  function ensureTourViewer() {
    if (tourViewer) {
      return tourViewer;
    }
    const lookAround = global.OfflineAI && global.OfflineAI.LookAround;
    const host = document.getElementById("tour-viewer");
    if (!lookAround || !host) {
      return null;
    }
    tourViewer = lookAround.createViewer(host, { onRoomChange: () => renderTourRooms() });
    return tourViewer;
  }

  function renderTourRooms() {
    const list = document.getElementById("tour-rooms");
    const tools = document.getElementById("tour-tools");
    const target = document.getElementById("tour-link-target");
    const empty = document.getElementById("tour-empty");
    const note = document.getElementById("tour-room-note");
    if (!list) {
      return;
    }
    const currentId = tourViewer ? tourViewer.currentRoomId() : null;
    list.innerHTML = "";
    tour.rooms.forEach((r) => {
      const card = document.createElement("div");
      card.className = "studio-tour-room" + (r.id === currentId ? " is-current" : "");
      const img = document.createElement("img");
      img.src = r.image;
      img.alt = r.name;
      img.title = "Look around " + r.name;
      img.addEventListener("click", () => ensureTourViewer() && tourViewer.showRoom(r.id));
      const name = document.createElement("input");
      name.className = "studio-tour-room-name";
      name.value = r.name;
      name.maxLength = 40;
      name.setAttribute("aria-label", "Room name");
      name.addEventListener("change", () => {
        r.name = name.value.trim() || r.name;
        name.value = r.name;
        tourViewer && tourViewer.setTour(tour);
        renderTourRooms();
      });
      const meta = document.createElement("p");
      meta.className = "studio-tour-room-meta";
      const arrows = (r.links || []).length;
      meta.textContent = `${arrows} arrow${arrows === 1 ? "" : "s"}` + (tour.start === r.id ? " · tour starts here" : "");
      const actions = document.createElement("div");
      actions.className = "studio-tour-room-actions";
      const first = document.createElement("button");
      first.type = "button";
      first.className = "studio-thumb-btn";
      first.textContent = "Start tour here";
      first.disabled = tour.start === r.id;
      first.addEventListener("click", () => {
        tour.start = r.id;
        renderTourRooms();
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "studio-thumb-btn";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        tour.rooms = tour.rooms.filter((x) => x.id !== r.id);
        tour.rooms.forEach((x) => {
          x.links = (x.links || []).filter((l) => l.to !== r.id);
        });
        if (tour.start === r.id) {
          tour.start = tour.rooms.length ? tour.rooms[0].id : null;
        }
        if (tourViewer) {
          tourViewer.setTour(tour);
          if (!tourViewer.currentRoomId() && tour.rooms.length) {
            tourViewer.showRoom(tour.rooms[0].id);
          }
        }
        renderTourRooms();
      });
      actions.appendChild(first);
      actions.appendChild(remove);
      card.appendChild(img);
      card.appendChild(name);
      card.appendChild(meta);
      card.appendChild(actions);
      list.appendChild(card);
    });

    const others = tour.rooms.filter((r) => r.id !== currentId);
    tools.hidden = !currentId || others.length === 0;
    const keep = target.value;
    target.innerHTML = "";
    others.forEach((r) => {
      const option = document.createElement("option");
      option.value = r.id;
      option.textContent = r.name;
      target.appendChild(option);
    });
    if (others.some((r) => r.id === keep)) {
      target.value = keep;
    }
    empty.hidden = tour.rooms.length > 0;
    document.getElementById("tour-download").disabled = !currentId;
    document.getElementById("tour-export").disabled = tour.rooms.length === 0;
    const current = tourRoom(currentId);
    if (note) {
      note.hidden = !(current && current.note);
      note.textContent = current && current.note ? current.note : "";
    }
  }

  function wireTour() {
    const form = document.getElementById("tour-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("tour-submit");
    const errorEl = document.getElementById("tour-error");
    const useStaged = document.getElementById("tour-use-staged");

    // "Use the current staged result" is live whenever the staging pane has one.
    global.setInterval(() => {
      useStaged.disabled = !lastStagedResult;
    }, 800);
    useStaged.addEventListener("click", () => {
      if (!lastStagedResult) {
        return;
      }
      tourStagedImage = lastStagedResult.image;
      useAsInput("tour-image", tourStagedImage);
      const kind = document.getElementById("tour-kind");
      kind.value = "photo";
      const stage = document.getElementById("tour-stage");
      stage.value = "none"; // already staged
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      const image = slotImages("tour-image")[0];
      if (!image) {
        errorEl.textContent = "Upload a room photo or panorama first (or use the current staged result).";
        errorEl.hidden = false;
        return;
      }
      if (tour.rooms.length >= 24) {
        errorEl.textContent = "A tour holds at most 24 rooms.";
        errorEl.hidden = false;
        return;
      }
      const lens = document.getElementById("tour-lens").value;
      const coverage = document.getElementById("tour-coverage").value;
      const payload = {
        image: image,
        kind: document.getElementById("tour-kind").value,
        lens_mm: lens ? Number(lens) : null,
        coverage: coverage ? Number(coverage) : null,
        stage: document.getElementById("tour-stage").value,
        style: (document.getElementById("staging-style") || {}).value || null,
        room: (document.getElementById("staging-room") || {}).value || null,
        palette: (document.getElementById("staging-palette") || {}).value || null,
        description: document.getElementById("tour-description").value.trim(),
        from_staged: !!tourStagedImage && image === tourStagedImage,
      };
      const nameInput = document.getElementById("tour-room-name");
      const name = nameInput.value.trim() || `Room ${tourRoomCounter + 1}`;
      submit.disabled = true;
      showJobError("tour", null);
      try {
        const job = await imageStudioApi.lookaround(payload);
        pollJob(
          "tour",
          job.id,
          { progressId: "tour-progress", phaseId: "tour-phase", fillId: "tour-progress-fill" },
          (finished) => {
            submit.disabled = false;
            const result = (finished.images || [])[0];
            if (!result) {
              showJobError("tour", "The job finished without an image.");
              return;
            }
            tourRoomCounter += 1;
            const meta = finished.meta || {};
            const room = {
              id: `room-${tourRoomCounter}`,
              name: name,
              image: result.data_url,
              startYaw: 0,
              links: [],
              note: (meta.notes || []).length ? "Note: " + meta.notes.join("; ") + "." : "",
            };
            tour.rooms.push(room);
            if (!tour.start) {
              tour.start = room.id;
            }
            // Ready for the next room: empty the photo slot and the name.
            nameInput.value = "";
            uploadSlots["tour-image"] = [];
            if (slotRenderers["tour-image"]) {
              slotRenderers["tour-image"]();
            }
            tourStagedImage = null;
            const viewer = ensureTourViewer();
            if (viewer) {
              viewer.setTour(tour);
              viewer.showRoom(room.id);
            }
            renderTourRooms();
          },
          (message) => {
            showJobError("tour", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });

    document.getElementById("tour-add-link").addEventListener("click", () => {
      const viewer = ensureTourViewer();
      const from = viewer && tourRoom(viewer.currentRoomId());
      const to = tourRoom(document.getElementById("tour-link-target").value);
      if (!from || !to) {
        return;
      }
      const view = viewer.getView();
      from.links = (from.links || []).filter((l) => l.to !== to.id);
      from.links.push({ to: to.id, yaw: view.yaw, pitch: -20 });
      if (document.getElementById("tour-link-both").checked) {
        // The way back goes behind you when you arrive in the other room.
        const back = global.OfflineAI.LookAround.wrapYaw((to.startYaw || 0) + 180);
        to.links = (to.links || []).filter((l) => l.to !== from.id);
        to.links.push({ to: from.id, yaw: back, pitch: -20 });
      }
      viewer.setTour(tour);
      renderTourRooms();
    });
    document.getElementById("tour-clear-links").addEventListener("click", () => {
      const current = tourViewer && tourRoom(tourViewer.currentRoomId());
      if (current) {
        current.links = [];
        tourViewer.setTour(tour);
        renderTourRooms();
      }
    });
    document.getElementById("tour-set-start").addEventListener("click", () => {
      const current = tourViewer && tourRoom(tourViewer.currentRoomId());
      if (current) {
        current.startYaw = tourViewer.getView().yaw;
        renderTourRooms();
      }
    });
    document.getElementById("tour-download").addEventListener("click", () => {
      const current = tourViewer && tourRoom(tourViewer.currentRoomId());
      if (!current) {
        return;
      }
      const link = document.createElement("a");
      link.href = current.image;
      link.download = `${current.name.replace(/[^\w-]+/g, "_") || "room"}_360.jpg`;
      link.click();
    });
    document.getElementById("tour-export").addEventListener("click", async () => {
      const exportBtn = document.getElementById("tour-export");
      exportBtn.disabled = true;
      try {
        const [threeSource, viewerSource] = await Promise.all([
          fetch("/js/vendor/three/three.min.js").then((r) => r.text()),
          fetch("/js/lookaround_viewer.js").then((r) => r.text()),
        ]);
        const html = global.OfflineAI.LookAround.buildExportHtml(tour, threeSource, viewerSource);
        const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = "look-around-tour.html";
        document.body.appendChild(link);
        link.click();
        link.remove();
        global.setTimeout(() => URL.revokeObjectURL(url), 10000);
      } catch (err) {
        errorEl.textContent = "Export failed: " + err.message;
        errorEl.hidden = false;
      } finally {
        exportBtn.disabled = tour.rooms.length === 0;
      }
    });
    renderTourRooms();
  }

  // -------------------------------------------------------------------------
  // Enhance -- one-click photo enhancer: CPU exposure/colour, denoise and
  // sharpen, then optional AI detail / face restore and an upscale (2026-12-08).
  // -------------------------------------------------------------------------

  function wireEnhance() {
    const form = document.getElementById("enhance-form");
    if (!form) {
      return;
    }
    const submit = document.getElementById("enhance-submit");
    const errorEl = document.getElementById("enhance-error");
    const summary = document.getElementById("enhance-summary");

    ["enhance-sharpen", "enhance-face-strength", "enhance-detail-strength"].forEach((id) => {
      const input = document.getElementById(id);
      const label = document.getElementById(`${id}-value`);
      input.addEventListener("input", () => {
        label.textContent = input.value;
      });
    });
    [["enhance-face", "enhance-face-options"], ["enhance-detail", "enhance-detail-options"]].forEach(
      ([boxId, panelId]) => {
        const box = document.getElementById(boxId);
        const panel = document.getElementById(panelId);
        box.addEventListener("change", () => {
          panel.hidden = !box.checked;
        });
      }
    );

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorEl.hidden = true;
      summary.hidden = true;
      const image = slotImages("enhance-image")[0];
      if (!image) {
        errorEl.textContent = "Upload a photo first.";
        errorEl.hidden = false;
        return;
      }
      submit.disabled = true;
      showJobError("enhance", null);
      try {
        const job = await imageStudioApi.enhance({
          image: image,
          auto_fix: document.getElementById("enhance-autofix").checked,
          denoise: document.getElementById("enhance-denoise").value,
          sharpen: Number(document.getElementById("enhance-sharpen").value),
          face_restore: document.getElementById("enhance-face").checked,
          face_strength: Number(document.getElementById("enhance-face-strength").value),
          ai_detail: document.getElementById("enhance-detail").checked,
          detail_strength: Number(document.getElementById("enhance-detail-strength").value),
          detail_prompt: document.getElementById("enhance-detail-prompt").value.trim(),
          scale: Number(document.getElementById("enhance-scale").value),
        });
        pollJob(
          "enhance",
          job.id,
          { progressId: "enhance-progress", phaseId: "enhance-phase", fillId: "enhance-progress-fill" },
          (finished) => {
            const result = (finished.images || [])[0];
            if (result) {
              showBeforeAfter("enhance", image, result.data_url);
            }
            renderResultsGrid("enhance", finished.images, { primarySlot: "enhance-image", primaryLabel: "Enhance again" });
            const meta = finished.meta || {};
            const steps = (meta.applied || []).join(", ") || "no change";
            const size = (meta.output_size || []).join("\u00d7");
            summary.textContent = `Applied: ${steps}${size ? ` \u2014 ${size} px` : ""}.`;
            summary.hidden = false;
            submit.disabled = false;
          },
          (message) => {
            showJobError("enhance", message);
            submit.disabled = false;
          }
        );
      } catch (err) {
        errorEl.textContent = err.message;
        errorEl.hidden = false;
        submit.disabled = false;
      }
    });
  }

  function init() {
    wireNav();
    wireAllPillGroups();
    wireAllUploadSlots();
    wireLightbox();
    wireGenerate();
    wireEdit();
    wireSketch();
    wireStyle();
    wireTryOn();
    wireTryOnDesigner();
    wireSubject();
    wireFaceSwap();
    wireStaging();
    wireImage3d();
    wireEnhance();
    wireTour();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  // Expose the API wrapper for reuse / debugging (mirrors text_hub.js's
  // OfflineAI.textHubApi convention). The page wiring above is self-contained.
  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.imageStudioApi = imageStudioApi;
})(window);
