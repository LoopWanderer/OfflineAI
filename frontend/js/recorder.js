/*
 * recorder.js -- reusable microphone recorder component (Task 5.1).
 *
 * getUserMedia({audio:true}) + MediaRecorder -> a staged webm clip, shown in
 * an <audio> preview and handed back as a base64 data URL -- the same
 * "everything travels as an in-memory data URL, no separate upload
 * endpoint" convention every Audio Studio tab's own upload dropzone uses
 * (frontend/js/audio_studio.js), just from a microphone instead of a file
 * picker. Mirrors the getUserMedia/MediaRecorder pattern
 * frontend/js/image_studio.js's rPPG mode established for the webcam
 * (Task 4.2), factored into a standalone, multi-instance component here
 * because THIS one has 3+ call sites across 2 phases: Clone Voice + Convert
 * Voice now (this task), Atelier's practice recordings from Phase 6
 * (dev_phases/PHASE_6_ATELIER.md).
 *
 * One instance per call site -- `OfflineAI.createAudioRecorder(options)`
 * builds its own little widget (a Record/Stop button, a running timer, an
 * error line, and an <audio> preview with Re-record) into a given
 * container, so two instances on the same page (Clone Voice's + Convert
 * Voice's) never collide over shared element ids.
 *
 * The microphone is only ever live WHILE recording: `stopStream()` (also
 * called automatically the instant a recording finishes or is cancelled)
 * releases every audio track, mirroring the app-wide privacy stance that
 * nothing keeps a capture device live longer than it must
 * (01_PROJECT_DESIGN.md Appendix A).
 *
 * Exposed as `OfflineAI.createAudioRecorder(...)`. Plain JS, no framework,
 * no build step, no CDN.
 */

(function (global) {
  "use strict";

  const DEFAULT_MAX_SECONDS = 60;
  const DEFAULT_MIME_CANDIDATES = ["audio/webm", "audio/ogg"];

  function createAudioRecorder(options) {
    const opts = options || {};
    const container =
      typeof opts.container === "string" ? document.getElementById(opts.container) : opts.container;
    if (!container) {
      return null;
    }
    const maxSeconds = opts.maxSeconds || DEFAULT_MAX_SECONDS;
    const mimeCandidates = opts.mimeCandidates || DEFAULT_MIME_CANDIDATES;

    // Build the widget's DOM once.
    container.classList.add("recorder");
    container.innerHTML = "";

    const controls = document.createElement("div");
    controls.className = "recorder-controls";
    const recordBtn = document.createElement("button");
    recordBtn.type = "button";
    recordBtn.className = "hub-secondary recorder-btn";
    recordBtn.textContent = "Record";
    const timerEl = document.createElement("span");
    timerEl.className = "recorder-timer";
    timerEl.hidden = true;
    controls.appendChild(recordBtn);
    controls.appendChild(timerEl);

    const hintEl = document.createElement("p");
    hintEl.className = "studio-note recorder-hint";
    hintEl.textContent = opts.hint || "";
    hintEl.hidden = !opts.hint;

    const errorEl = document.createElement("p");
    errorEl.className = "hub-error recorder-error";
    errorEl.hidden = true;

    const preview = document.createElement("div");
    preview.className = "recorder-preview";
    preview.hidden = true;
    const audioEl = document.createElement("audio");
    audioEl.className = "recorder-audio";
    audioEl.controls = true;
    const rerecordBtn = document.createElement("button");
    rerecordBtn.type = "button";
    rerecordBtn.className = "hub-secondary recorder-rerecord";
    rerecordBtn.textContent = "Re-record";
    preview.appendChild(audioEl);
    preview.appendChild(rerecordBtn);

    container.appendChild(controls);
    container.appendChild(hintEl);
    container.appendChild(errorEl);
    container.appendChild(preview);

    let stream = null; // live MediaStream while recording
    let recorder = null; // active MediaRecorder
    let countdownTimer = null;
    let elapsedSeconds = 0;
    let clip = null; // {dataUrl, mimeType, durationS}

    function showError(message) {
      errorEl.textContent = message || "";
      errorEl.hidden = !message;
    }

    // Release the microphone -- called on stop/cancel, on re-record, and
    // exposed so the page can call it on tab-switch-away / pagehide.
    function releaseStream() {
      if (countdownTimer) {
        clearInterval(countdownTimer);
        countdownTimer = null;
      }
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch (err) {
          /* already stopped */
        }
      }
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        stream = null;
      }
      timerEl.hidden = true;
      recordBtn.disabled = false;
      recordBtn.textContent = "Record";
    }

    function reset() {
      releaseStream();
      clip = null;
      preview.hidden = true;
      audioEl.removeAttribute("src");
      showError(null);
    }

    function finishRecording() {
      if (recorder && recorder.state !== "inactive") {
        recorder.stop(); // the "stop" listener below builds the clip + releases the stream
      }
    }

    function startRecording() {
      showError(null);
      if (!global.navigator.mediaDevices || !global.navigator.mediaDevices.getUserMedia) {
        showError("This browser does not support microphone recording -- use Upload instead.");
        return;
      }
      recordBtn.disabled = true;
      global.navigator.mediaDevices
        .getUserMedia({ audio: true })
        .then((mediaStream) => {
          if (!global.MediaRecorder) {
            showError("This browser cannot record audio -- use Upload instead.");
            mediaStream.getTracks().forEach((track) => track.stop());
            recordBtn.disabled = false;
            return;
          }
          stream = mediaStream;
          let recOptions = {};
          for (let i = 0; i < mimeCandidates.length; i++) {
            if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(mimeCandidates[i])) {
              recOptions = { mimeType: mimeCandidates[i] };
              break;
            }
          }
          const chunks = [];
          try {
            recorder = new MediaRecorder(stream, recOptions);
          } catch (err) {
            recorder = new MediaRecorder(stream);
          }
          recorder.addEventListener("dataavailable", (event) => {
            if (event.data && event.data.size > 0) {
              chunks.push(event.data);
            }
          });
          recorder.addEventListener("stop", () => {
            const finishedSeconds = elapsedSeconds;
            const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
            releaseStream();
            if (blob.size === 0) {
              return; // cancelled before any data was captured -- nothing to stage
            }
            const reader = new FileReader();
            reader.onload = () => {
              clip = { dataUrl: reader.result, mimeType: blob.type, durationS: finishedSeconds };
              audioEl.src = clip.dataUrl;
              preview.hidden = false;
              if (opts.onChange) {
                opts.onChange(clip);
              }
            };
            reader.readAsDataURL(blob);
          });

          recorder.start();
          recordBtn.disabled = false;
          recordBtn.textContent = "Stop";
          elapsedSeconds = 0;
          timerEl.hidden = false;
          timerEl.textContent = "● 0s";
          countdownTimer = setInterval(() => {
            elapsedSeconds += 1;
            timerEl.textContent = "● " + elapsedSeconds + "s";
            if (elapsedSeconds >= maxSeconds) {
              finishRecording();
            }
          }, 1000);
        })
        .catch((err) => {
          showError("Could not access the microphone: " + (err.message || err.name));
          recordBtn.disabled = false;
        });
    }

    recordBtn.addEventListener("click", () => {
      if (recorder && recorder.state === "recording") {
        finishRecording();
      } else {
        startRecording();
      }
    });
    rerecordBtn.addEventListener("click", reset);

    return {
      /** The staged clip {dataUrl, mimeType, durationS}, or null if none. */
      getClip: () => clip,
      /** Discard any staged/in-progress clip and return to idle. */
      reset: reset,
      /** Release the microphone immediately (tab-switch-away / pagehide). */
      stopStream: releaseStream,
    };
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.createAudioRecorder = createAudioRecorder;
})(window);
