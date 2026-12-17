# Verify Phase 1 — Text Hub offline checklist

The phase-closing acceptance test for **Phase 1 — Text Hub**. Run it on the
**production-spec machine** (Linux, 16 GB NVIDIA card) with the **network
cable physically out**, after `docs/VERIFY_PHASE0.md` is green. When every
box below is ticked, Phase 1 is done.

> **What Phase 1 delivers (the thing under test):** the Text Hub page's four
> cards — **Chatbot** (16 personas + general, session-aware, streamed),
> **Translation** (seven languages), **Essay Writer**, and **Novel Writer**
> (long-book pipeline) — all running **with the network unplugged**. Since
> 2026-12-08 only the Chatbot and the Essay Writer ground on the shared
> Knowledge Base, and only with their "Use Knowledge Base" switch on (off by
> default); both also take attached files.
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 1 — Text Hub → Offline verify"
> and "Definition of Done"; `dev_phases/PHASE_1_TEXT_HUB.md` Task 1.7.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase1.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script
> runs **for real in mock mode** — every routing / persona / session /
> idle-policy / KB-grounding / Model-Manager / job / streaming code path
> executes; only the engine *outputs* (the chat reply, the translation, the
> essay/novel prose) and the VRAM *numbers* (the Model Manager's estimates,
> not a `pynvml` reading) are mocked. So a green run here proves the
> **plumbing**, not model quality, translation fidelity, essay/novel prose
> quality, or the real gigabytes. Everything that needs the real
> Qwen2.5-VL weights, real bge-m3 semantics, or the 16 GB card is registered
> in `docs/DEFERRED_VERIFICATION.md` (rows **DV-040 … DV-070**, plus
> **DV-276 … DV-278** for the 2026-12-08 KB switch, attached files and the
> Artist/Musician personas) and
> confirmed by re-running this exact checklist in **real mode** in Phase 8.
>
> **Also unlike `docs/VERIFY_PHASE0.md`'s helper script**, `verify_phase1.py`
> boots the app **in-process** (via `TestClient`), not as a separate
> `uvicorn` subprocess — it needs to both inspect exactly what reached the
> sandbox VLM mock (to prove session recall / persona routing / clear-on-
> switch, none of which are visible in the mock's reply *text*) and run with
> shortened idle-unload windows. See the script's own module docstring for
> the full rationale. It is still run with one command either way.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phase 0 is green.** `docs/VERIFY_PHASE0.md`'s checklist passed on
  this machine (offline install complete, real mode selected, network
  already confirmed disconnected).
- [ ] **Real mode is selected.** `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real`, plus `whisper=real` for
  audio/video KB items) is set so the real
  Qwen2.5-VL (llama.cpp) and bge-m3 engines are used. *(In the sandbox this
  stays `mock`; the checklist still runs, proving plumbing.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-068.**
- [ ] **(Real mode only) generous idle windows are exported first**, since a
  single real generation call can itself take longer than the sandbox's 3s
  default:
  ```bash
  export OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S=30
  export OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=30
  export OFFLINE_AI_IDLE_SWEEP_INTERVAL_S=5
  ```
  (matches `docs/DEFERRED_VERIFICATION.md` row DV-043's own guidance; the
  script's wait budget scales automatically with whatever you export.)

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase1.py`. It boots
the Text Hub app in-process, drives every API-level check end to end, and
prints **PASS/FAIL per item**.

```bash
env/bin/python scripts/verify_phase1.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the Knowledge Base store, and in real mode it starts its own
llama-server on port 8080. In real mode each job waits up to `--timeout S`
(1800 s by default), and `--out DIR` saves the replies, translations, essay and
novel, to read.

- [ ] The script finishes with **`PHASE 1 OFFLINE VERIFY: PASS (13/13
  checks passed)`** and exit code 0. **DV-067.**

The 13 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item it supports | Real-HW row |
|----|-----------------|----------------------------|-------------|
| P1-01 | Offline switches set (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_HOME`); the no-outbound-traffic check is the manual §0 | §0 | DV-068 |
| P1-02 | Personas + routing (all 16 + general) | §2 | DV-040 |
| P1-03 | Chatbot streams (SSE) + recalls within a session | §2 | DV-041, DV-016 |
| P1-04 | Persona switch clears the session | §3 | — |
| P1-05 | Translation: all seven languages (spot-check 3) | §4 | DV-048 |
| P1-06 | Essay Writer generates | §5 | DV-054 |
| P1-07 | Novel Writer generates a 2-chapter novel | §5 | DV-060, DV-064 |
| P1-08 | KB-grounded answer works offline | §6 | DV-045 |
| P1-09 | Chatbot idle unload fires | §7 | DV-043 |
| P1-10 | Service idle unload fires (translate) | §7 | DV-052/DV-059/DV-065 |
| P1-11 | Release VRAM returns to baseline | §8 | DV-003/DV-013 |
| P1-12 | Session wipe leaves nothing on disk | §9 | — |
| P1-13 | Peak VRAM stayed within the 16 GB budget | §7 (VRAM column) | DV-069 |

The remaining sections are the **human eyeball** checks the script cannot
make (the persona chip renders, the reply visibly types out, the "session
cleared" banner shows, the download buttons work) plus the exact per-item
expectations. Tick each after you observe it. **DV-070.**

---

## 2. Chatbot: streams, recalls, and every persona answers in character

- [ ] Open `http://127.0.0.1:8000/pages/text_hub.html` → **Chatbot** (the
  default view). Type a message; the reply fills the bubble
  **token-by-token**, not in one lump.
- [ ] State a fact ("my project is codenamed Kestrel"), send two more
  messages, then ask a question only answerable from the first message. The
  reply correctly **recalls** the fact — proving session-aware history
  (verbatim + the rolling summary once the session is long enough).
  **DV-041** (and **DV-016** for the rolling-summary path specifically).
- [ ] For **each of the sixteen persona chips**, ask a matching question
  (MathGPT: "solve 2x+3=11 step by step"; Chef: "substitute for
  buttermilk"; Software Engineer: "review this Python function"; …) and
  confirm the reply is genuinely **in character** for that domain, and that
  Finance/Health/HR include their responsible caveat. **DV-040**; the
  Artist and Musician (added 2026-12-08) are **DV-277**.
- [ ] Musician: ask for the lyrics of a well-known song — the answer ends
  with the note that lyric recall is unreliable; attach the lyrics as a
  `.txt` and ask again — the quote matches the file exactly. **DV-278.**
- [ ] **Attach files** to the chat (a PDF and a DOCX holding a fact the
  model can't know); ask about it — the reply uses the fact and shows a
  "read:" chip. **DV-276.**
- [ ] Drop an image into the chat and ask about it — the vision answer
  describes the real picture (not a placeholder), grounded on the actual
  pixels through the memory guard. **DV-042.**
- [ ] Paste ~100,000 characters into the chat and send. The bubble shows
  `[error] This message is too long for the model (… the model holds 16384).
  Send a shorter one.` Then send "What is 2+2?": it gets a normal answer (the
  failed message left the history, KI-011). **DV-298.**

*Automated echo:* **P1-02** (all 16 + general list, and each persona's
system prompt provably reaches the model), **P1-03** (SSE streaming + the
turn-3-recalls-turn-1 proof).

## 3. Persona switch clears the session

- [ ] With an active conversation, click a **different** persona chip (or
  click the active chip again to return to General). The visible chat log clears and a **"session
  cleared"** message/banner shows.
- [ ] Ask a follow-up that would only make sense if the prior history
  leaked (e.g. "what did I just tell you?") — the model has no memory of
  the pre-switch conversation.

*Automated echo:* **P1-04** (`turns_cleared` in the API response, and — in
mock mode — the prior secret is provably absent from the next prompt sent
to the model; a switch with nothing to clear correctly reports
`cleared=false`, not a hardcoded `true`).

## 4. Translation: all seven languages

- [ ] Open the **Translation** card. Translate a representative paragraph
  into **each of the seven languages** (English, Spanish, French, German,
  Russian, Chinese, Japanese) — every one returns a finished translation
  with no commentary/preamble in the output.
- [ ] **Spot-check at least three** (e.g. one you can read, plus two
  others) for fluency and faithfulness, or via back-translation. **DV-048.**
- [ ] Submit a 5,000+ word document and confirm it completes via chunking: the bar
  counts the parts ("Translating part 3 of 12"), the translation so far grows
  below it, and the whole text comes back in the target language. Where the AI
  still got a part wrong, a note says so. **DV-320.**
  (Translation no longer uses the Knowledge Base, so the old glossary check,
  DV-049, is retired.)

*Automated echo:* **P1-05** (all seven languages return a well-formed
translation; three are additionally spot-checked with a long,
multi-paragraph input that must chunk into several VLM calls).

## 5. Essay Writer and a 2-chapter novel generate

- [ ] Submit an essay (topic + type + ~1500 words); watch the **live
  per-section progress** (outline → section 1 → section 2 → …), then read
  the assembled essay — it reaches roughly the target length and reads
  coherently. **DV-054.**
- [ ] Submit a **2-chapter** novel (a short premise, `target_chapters=2`);
  watch the chapter/scene progress, then read both chapters — names,
  voice, and the timeline hold across the two chapters. This is a quick
  smoke test, distinct from Task 1.6's own 5-chapter validation novella
  (**DV-060**) which is the risk-register gate (**DV-064**) for the full
  200–300pp path. The page calls the book a draft in which events can repeat,
  beside the form and above the finished book (the owner's answer BB).
- [ ] While the novel is being written, start an essay: it is refused with "A novel
  is still being written, and only one can be written at a time. …" (KI-014). Then
  click **Cancel** beside the novel's bar: it ends with "Stopped: you cancelled it."
  within seconds, the VLM stays loaded, and the essay can be started. **DV-318.**
- [ ] Download both as `.md`/`.txt`.

*Automated echo:* **P1-06** (the essay job completes, assembled with a
title + headings, non-zero word count), **P1-07** (the 2-chapter novel job
completes and its **structural** consistency check — named cast, timeline,
every thread resolved, the central one included — passes (in real mode a
question of the plot left open is only a note; a book that repeats itself still
fails, KI-187); the token log shows **zero** context-window overflows).

## 6. A KB-grounded answer works offline

- [ ] Tick **Use Knowledge Base** on the Chatbot. With the Knowledge Base
  **empty**, ask a question the model gets wrong, is unsure about, or has
  no post-training knowledge of. Note the model-only answer (no "grounded
  on" chip).
- [ ] Add the correcting document via the Knowledge Base page. Ask the
  **same** question again with the switch **off** — still model-only, no
  chip. Then with it **on** — the reply is now correct, cites/uses the
  document's fact, and shows the **"grounded on: `<file>`"** chip.
  **DV-045.** All of this with the network still unplugged — the
  Knowledge Base is entirely local FAISS + local files.
- [ ] Add a photo to the KB and, while its row shows `captioning image`, send
  a chat message. The bubble shows `[error] POST /api/text_hub/chat failed: 503
  Busy: the Knowledge Base's document processing is still running. Try again
  when it finishes.`
  Once the row reads Ready, the same message is answered (KI-001). **DV-295.**

*Automated echo:* **P1-08** (empty KB → no `sources` event on the wire;
after adding the correcting document, the same question with the switch off
still has none, and with it on the reply carries a `sources` event naming it — the grounding *mechanism*, not the model's
knowledge, which is what DV-045 needs real weights to prove).

## 7. VRAM stays under 16 GB, and idle unloads fire

- [ ] Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) across the whole
  session above (chat, translation, essay, novel) — it never exceeds
  **16 GB**. **DV-069.**
- [ ] Send one chat message, then leave the machine idle with **no further
  activity** — the VLM auto-unloads after the chatbot's ~10-minute window
  (or whatever you shortened it to) with **no user action**. Separately,
  confirm a **persona switch** (§3) does **not** unload the model — only a
  chat clears. **DV-043.**
- [ ] Submit one translation, then leave the product (navigate away) — the
  VLM unloads **immediately** (service-style), unlike the chatbot's linger (if a
  chat message was sent within the chatbot window, the VLM stays until that
  window ends).
  Submit another translation and leave it idle — it also auto-unloads
  after its own ~5-minute window with no further submissions.
  **DV-052** (translate), **DV-059** (essay), **DV-065** (novel).

*Automated echo:* **P1-09** (chatbot-style idle unload, shortened window),
**P1-10** (service-style: immediate on leaving the product, and idle
auto-unload), **P1-13** (the peak VRAM sampled across the whole automated
run stayed within the 16 GB budget — the sandbox meter is the Model
Manager's estimate; DV-069 is the real `nvidia-smi` confirmation).

## 8. Release VRAM returns to baseline

- [ ] With a Text Hub model resident (e.g. after a chat message), note the
  VRAM bar, then click **Release VRAM** on the dashboard. The bar drops
  back to baseline within seconds and `nvidia-smi` confirms the GPU memory
  is freed. **DV-003 / DV-013** (already proven generically in Phase 0;
  this re-confirms it from inside Text Hub).

*Automated echo:* **P1-11** (`POST /api/vram/release` → `loaded_models ==
[]`, `estimated_vram_gb == 0`, meter back to the pre-load baseline).

## 9. Session wipe on exit leaves nothing on disk

- [ ] Drop an image into the chat, then start (but don't wait out) an essay
  or novel job. **Leave the page** (close the tab / navigate away). The
  per-session temp-uploads folder (which held the dropped image) is
  gone; a later poll of the job's id 404s. The server log shows
  `session 'text_hub': wipe cancelled 1 running job(s)`, then the job stopping
  (`essay|novel job … cancelled mid-generation` or `job … ended: Stopped: the
  page was left.`) after its current call (KI-002).
  **DV-294.**
- [ ] Confirm the **shared Knowledge Base is untouched** by any of the
  above — Text Hub's session wipe only ever clears Text Hub's own
  ephemeral state (chat history, temp uploads, in-flight jobs, a novel's
  session-local draft index), never the shared KB.

*Automated echo:* **P1-12** (a dropped chat image's temp file + a live
essay job both exist pre-wipe; after leaving the product the temp folder is
gone, the job 404s, and an unrelated document added to the shared KB in the
same run is still there).

---

## 10. Whole-product offline round-trip (Definition of Done)

- [ ] With the **cable still out**, open Text Hub, use **all four cards**
  (chat, translate, essay, novel), watch the VRAM meter **rise** on each
  lazy-load, then **Release VRAM** and watch it drop to baseline. The full
  round-trip — open → load → task → unload → wipe — completes offline.
  **DV-067 / DV-068.**

---

## Exit criteria

- [ ] `scripts/verify_phase1.py` → **PASS (13/13)** in **real** mode with
  the network out (**DV-067**; passed 13/13 in real mode on machine 3, last on
  2026-12-17, with the network connected. P1-05 also fails when parts of a
  translation come back in English, KI-185).
- [ ] Every manual box above ticked (**DV-068 / DV-070** and the
  per-feature DV rows they cite — DV-040 … DV-066, DV-276 … DV-278, DV-294,
  DV-295, DV-298, DV-318 and DV-320).
- [ ] Peak VRAM observed during the run recorded below. (Linux, machine 3,
  2026-12-16: 7.22 GB, 405 s.)
- [ ] Committed and tagged **`phase-1-complete`**
  (`dev_phases/PHASE_1_TEXT_HUB.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase1.py` (mock mode)
> prints `PHASE 1 OFFLINE VERIFY: PASS (13/13 checks passed)` and reports
> **peak VRAM 6.05GB / 16GB budget** — the Model Manager's estimate for the
> VLM alone (Text Hub never loads anything heavier), proving every code
> path. The real-engine / real-VRAM / cable-out confirmations are
> **DV-040 … DV-070** in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
>
> **Peak VRAM recorded (production machine, real mode, network out):**
> _fill in after the Phase 8 run —_ `____.__ GB / 16 GB`.
