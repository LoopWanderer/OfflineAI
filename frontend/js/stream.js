/*
 * stream.js -- read the SSE token stream (fetch() + ReadableStream) into a
 * chat bubble.
 *
 * One reusable function, `OfflineAI.streamChat(options)`: POST a prompt to
 * an SSE endpoint (POST /api/dev/chat by default), read the response body
 * incrementally with fetch() + a ReadableStream reader, parse each
 * `data:` event, and invoke a callback per token so the caller can fill a
 * chat bubble token-by-token (the live "typing" effect).
 *
 * Wire format (produced by backend/vlm.py sse_token_stream, see
 * 01_PROJECT_DESIGN.md "Streams chatbot replies (Server-Sent Events)"):
 *
 *     data: {"sources": [...]}\n\n              -> onSources(sources)   (optional prelude)
 *     data: {"attachments": [...]}\n\n          -> onAttachments(names) (optional prelude)
 *     data: {"token": "<one token>"}\n\n     -> onToken(token, fullSoFar)
 *     data: {"error": "<message>"}\n\n         -> onError(message)
 *     data: [DONE]\n\n                          -> stream complete
 *
 * The optional `sources` prelude event (Task 1.3 KB grounding) carries the
 * Knowledge-Base sources an answer is grounded on, sent BEFORE the first
 * token so the caller can render the "grounded on: X" chips as the reply
 * starts. A caller that passes no onSources handler simply ignores it.
 *
 * Closing the tab mid-stream aborts the fetch (the browser closes the
 * socket, and callers can also pass an AbortSignal), which the server
 * sees as a disconnect and uses to stop generation.
 *
 * Plain JS, no framework, no build step, no CDN. Built in Task 0.7
 * (dev_phases/PHASE_0_FOUNDATION.md).
 */

(function (global) {
  "use strict";

  const DONE = "[DONE]";

  /**
   * Pull the payload out of one raw SSE event (the text between two blank
   * lines). Concatenates every `data:` field, stripping a single optional
   * space after the colon, per the SSE spec. Returns null for an event
   * with no data field (e.g. a comment/keep-alive line).
   */
  function parseEventData(rawEvent) {
    const dataLines = [];
    for (const line of rawEvent.split("\n")) {
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(line.startsWith("data: ") ? 6 : 5));
      }
    }
    return dataLines.length ? dataLines.join("\n") : null;
  }

  /**
   * Stream a chat reply token-by-token.
   *
   * @param {Object} options
   * @param {string} [options.prompt]      the user's message (legacy body path).
   * @param {string} [options.system]     an optional system/persona prompt.
   * @param {string} [options.productId]  product the VLM loads under (default text_hub).
   * @param {Object} [options.body]       an explicit POST body -- when given it is
   *                                      sent verbatim and prompt/system/productId are
   *                                      ignored (lets callers with a different request
   *                                      shape, e.g. Text Hub's {message, persona, images},
   *                                      reuse this same SSE reader).
   * @param {string} [options.url]        the SSE endpoint (default /api/dev/chat).
   * @param {AbortSignal} [options.signal] abort to stop reading + disconnect.
   * @param {function(string,string):void} [options.onToken] (token, fullSoFar).
   * @param {function(string):void} [options.onError]  called on an in-band error event.
   * @param {function(Array):void} [options.onSources]  called with the KB grounding
   *                                      sources (the "grounded on: X" chips), if any.
   * @param {function(Array):void} [options.onAttachments] called with the names of
   *                                      the attached files this reply drew on, if any.
   * @returns {Promise<string>} the full concatenated reply once [DONE] arrives.
   */
  async function streamChat(options) {
    const opts = options || {};
    const {
      prompt,
      system,
      productId,
      url = "/api/dev/chat",
      signal,
      onToken,
      onError,
      onSources,
      onAttachments,
    } = opts;

    // An explicit `body` wins verbatim; otherwise build the legacy
    // {prompt, system?, product_id?} shape (the dev chat page).
    let body;
    if (opts.body !== undefined) {
      body = opts.body;
    } else {
      body = { prompt };
      if (system) {
        body.system = system;
      }
      if (productId) {
        body.product_id = productId;
      }
    }

    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok) {
      let detail = response.statusText;
      try {
        const errBody = await response.json();
        detail = errBody.detail || detail;
      } catch (err) {
        // no JSON error body -- keep the status text
      }
      throw new Error(`POST ${url} failed: ${response.status} ${detail}`);
    }
    if (!response.body) {
      throw new Error("streaming not supported: response has no readable body");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let full = "";
    let done = false;

    // Handle one SSE event's parsed data payload. Returns true when the
    // stream should stop (a [DONE] terminator was seen).
    function handle(dataStr) {
      if (dataStr === null) {
        return false;
      }
      if (dataStr === DONE) {
        return true;
      }
      let parsed;
      try {
        parsed = JSON.parse(dataStr);
      } catch (err) {
        console.error("stream.js: could not parse SSE data:", dataStr, err);
        return false;
      }
      if (parsed.error) {
        if (onError) {
          onError(parsed.error);
        }
        return false;
      }
      if (Array.isArray(parsed.sources)) {
        // The KB grounding prelude (Task 1.3) -- the sources the answer is
        // grounded on, for the "grounded on: X" chips. Arrives before tokens.
        if (onSources) {
          onSources(parsed.sources);
        }
        return false;
      }
      if (Array.isArray(parsed.attachments)) {
        // Text Hub's attached-files prelude: which attached files were read
        // for this reply. Arrives before tokens.
        if (onAttachments) {
          onAttachments(parsed.attachments);
        }
        return false;
      }
      if (typeof parsed.token === "string") {
        full += parsed.token;
        if (onToken) {
          onToken(parsed.token, full);
        }
      }
      return false;
    }

    try {
      while (!done) {
        const { value, done: readerDone } = await reader.read();
        if (readerDone) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });

        // SSE events are separated by a blank line ("\n\n").
        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          if (handle(parseEventData(rawEvent))) {
            done = true;
            break;
          }
        }
      }
      // Flush any final event not terminated by a trailing blank line.
      if (!done && buffer.trim()) {
        handle(parseEventData(buffer));
      }
    } finally {
      // Releasing the reader lets the browser close the underlying
      // connection if we stopped early (aborted / [DONE] mid-buffer).
      try {
        reader.releaseLock();
      } catch (err) {
        // reader already released -- ignore
      }
    }

    return full;
  }

  global.OfflineAI = global.OfflineAI || {};
  global.OfflineAI.streamChat = streamChat;
})(window);
