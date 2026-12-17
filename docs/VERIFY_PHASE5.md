# Verify Phase 5 — Audio Studio offline checklist

The phase-closing acceptance test for **Phase 5 — Audio Studio** (Text→Speech
/ Transcribe / Clone Voice / Make Music). Run it on the
**production-spec machine** (Linux, 16 GB NVIDIA card) with the **network
cable physically out**, after `docs/VERIFY_PHASE0.md` through
`VERIFY_PHASE3.md` are green (Phase 4's features were removed, so it has no
checklist). When every box below is ticked, Phase 5 is
done.

> **What Phase 5 delivers (the thing under test):** all speech and music in
> one product (`dev_phases/PHASE_5_AUDIO_STUDIO.md`) — **XTTS-v2** as the
> single voice engine (text→speech in all 7 languages + zero-shot cloning
> from a ~6s reference), **faster-whisper large-v3** transcription
> (timestamps, language auto-detect, `.txt`/`.srt` export, reusing the
> Phase-0 Knowledge-Base whisper integration), and **ACE-Step** music generation
> (instrumental, text+lyrics→sung, reference-voice approximation, and the
> "your singing + generated backing" mix, plus retake/repaint/extend). Every
> engine loads lazily on submit through the Model Manager and the phase's own
> header states the rule plainly: **"one engine at a time"** — XTTS (~2.5GB),
> whisper (~2–3GB) and ACE-Step (~8.5GB; the header's <4GB was wrong, KI-165)
> must never co-reside on the 16GB card. (RVC voice/singing conversion, the Convert Voice tab, was removed on
> 2026-12-12, owner decision.)
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 5 → Offline verify";
> `dev_phases/PHASE_5_AUDIO_STUDIO.md` Task 5.6's own "Done when": *network
> disconnected — TTS in all 7 languages; clone from 6s and synthesize;
> transcribe with timestamps + srt; speech AND singing conversion; music
> (instrumental, sung, vocal mix); engines load on submit and swap
> one-at-a-time (verify from Model Manager logs that XTTS→RVC→ACE
> transitions unload predecessors); idle unloads; Release VRAM → baseline;
> session wipe clears recordings/results.* (The conversion items left with
> Convert Voice on 2026-12-12.)

> **A real gap this task found and fixed.** Tasks 5.2–5.5 each acquire their
> own engine correctly, but all Audio Studio tabs share **one product
> id** (`AUDIO_STUDIO_PRODUCT_ID = "audio_studio"`). The Model Manager's
> ordinary one-**product**-at-a-time rule only fires when a *different*
> product acquires models — it does **not** fire when the same product
> switches from one of its own engines to another. Before this task, only
> `tts.acquire_engine` (XTTS ↔ Higgs) checked for a resident *sibling engine*
> and swapped it out first; `stt.acquire` and `music.acquire` did not, so calling Transcribe after Text→Speech left
> **both** `tts` and `stt` resident at once (confirmed empirically before the
> fix: `loaded_models == ['tts', 'stt']`, 7.5GB). This was already flagged as
> an open design question in `docs/DEFERRED_VERIFICATION.md` **DV-192**
> ("decide whether … requires an explicit swap … before Phase 9
> acceptance"). This task resolves it: `config.AUDIO_STUDIO_ENGINE_KEYS`
> lists all four MODEL_TABLE keys Audio Studio's own engines occupy
> (`tts`, `tts_emotional`, `stt`, `music`), and each of
> `tts.acquire_engine` / `stt.acquire` / `music.acquire` now checks that full set for a resident sibling and calls
> `manager.unload_product(product_id)` before acquiring — generalizing the
> XTTS↔Higgs pattern to the whole tab set. §8 below is the log excerpt
> proving the fix.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase5.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real** in mock mode — every routing / Model-Manager / idle-policy /
> session / engine-swap code path executes, including the **service-policy
> lazy-load/unload**, the **one-engine-at-a-time swap** (this task's fix),
> the **idle sweep**, and the **VRAM accounting**. Only each engine's
> *output* is mocked: XTTS/Higgs/ACE-Step each write a deterministic
> placeholder WAV keyed on their real inputs (language/voice/text,
> prompt+lyrics+seed) so two different requests
> can be told apart by pitch, and whisper fabricates timestamped segments
> from the real probed clip duration. So a green run here proves the
> **plumbing, the swap ORDER, the idle-unload MECHANISM, and the VRAM
> accounting** — not real speech/singing/music quality or real gigabytes.
> Everything that needs the real XTTS-v2/whisper/ACE-Step weights, real
> audio quality, a browser, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (Phase-5 rows **DV-180…DV-208** from Tasks
> 5.1–5.5, plus this task's **DV-209…DV-210**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phases 0–3 are green** on this machine (Phase 4 has no checklist: its features were removed).
- [ ] **Real mode is selected**, with the Phase-5 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=tts=real,whisper=real,music=real`)
  so real XTTS-v2 / faster-whisper /
  ACE-Step are used. *(In the sandbox this stays `mock`; the checklist
  still runs, proving plumbing + orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable and
  disable Wi-Fi **before** running the checklist. **DV-209.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase5.py`. It boots
Audio Studio in-process, drives **all 7 TTS languages**, **Clone Voice from a
~6s reference**, **Transcribe**, **all three
Make Music flows**, the **full engine-swap chain**, an **idle unload**,
**Release VRAM**, and a **session wipe**, and prints **PASS / FAIL per item**.

```bash
env/bin/python scripts/verify_phase5.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the app's session files and Knowledge Base.

In real mode each job waits up to `--timeout S` (1800 s by default, 30 s in mock
mode), P5-05 transcribes a sentence the app has spoken itself, the idle window is
30 s instead of 3, and "nothing loaded" (P5-02, P5-10, P5-11) is the run's starting
reading plus 1 GB. On machine 3 it passes 13 of 13 (2026-12-16, with the network
connected).

- [ ] The script finishes with **`PHASE 5 OFFLINE VERIFY: PASS (13 passed, 0
  failed / 13 checks)`** and exit code 0. **DV-209.**

The 13 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P5-01 | Offline environment | §0 | DV-209 |
| P5-02 | Opening Audio Studio loads no model (all 4 tabs) | §2 | — |
| P5-03 | Text→Speech: all 7 languages synthesize, only XTTS resident | §3 | DV-181 |
| P5-04 | Clone Voice: save a ~6s reference, synthesize with it (audibly differs from default) | §3 | DV-182, DV-186 |
| P5-05 | Transcribe: timestamps + `.srt`/`.txt` export, only whisper resident | §5 | DV-187, DV-188, DV-189, DV-190 |
| P5-06 | Make Music: instrumental (prompt only) | §7 | DV-202 |
| P5-07 | Make Music: sung (lyrics + `[verse]`/`[chorus]` tags) | §7 | DV-203 |
| P5-08 | Make Music: vocal mix (generate instrumental, mix user vocal over it) | §7 | DV-202, DV-206, DV-208 |
| P5-09 | Engines swap ONE-AT-A-TIME across the whole chain, log-verified | §8 | DV-210 |
| P5-10 | Idle unload frees a resident engine with no activity | §9 | DV-191 |
| P5-11 | Release VRAM → baseline | §10 | DV-184, DV-191, DV-205 |
| P5-12 | Session wipe clears the voice library + every job + temp uploads/results | §11 | DV-209 |
| P5-13 | Peak VRAM stayed within the 16GB card (one engine at a time, never stacked) | §12 | DV-184, DV-191, DV-205 |

(The Convert Voice checks, formerly P5-06/P5-07, were removed with the tab on 2026-12-12; see §6.)

The remaining sections are the **human eyeball** checks the script cannot
make (the synthesized speech actually sounds like the target language and
the cloned voice, the generated music is actually listenable, a real microphone round-trip)
plus the exact per-item expectations. Tick each after you observe it.

---

## 2. Opening Audio Studio loads no model

- [ ] Open `http://127.0.0.1:8000/pages/audio_studio.html`. All four tabs
  (Text→Speech, Transcribe, Clone Voice, Make Music) render
  with the VRAM meter at baseline until a tab's form is submitted.

*Automated echo:* **P5-02** (`POST /api/products/audio_studio/activate` →
`loaded_models: []`, `estimated_vram_gb: 0`).

## 3. Text→Speech — all 7 languages, Clone Voice from a ~6s reference

- [ ] On Text→Speech, synthesize one sentence in each of the 7 languages
  (en/es/fr/de/ru/zh/ja). Each produces a natural, intelligible clip in that
  language, with the VRAM meter rising to ~2.5GB (only XTTS resident) and
  back to baseline once released. **DV-181, DV-184.** (A language that reads
  "(not installed)" lacks its extra packages: `docs/INSTALL_OFFLINE.md` §1.2.)
- [ ] On Clone Voice, **record or upload a ~6s clean reference clip**, click
  **Save voice**, then synthesize on Text→Speech with that saved voice. The
  result is recognizably the reference speaker's timbre (optionally try it
  in a second language — cross-language cloning). **DV-182.**
- [ ] Synthesize a long multi-paragraph script and listen across the
  sentence-chunk joins — no audible seams or clipped words. **DV-183.**
- [ ] Record the clone reference with the browser's actual microphone
  (`getUserMedia` → `MediaRecorder`, a compressed webm/opus clip) rather than
  uploading a `.wav`, and clone from that. **DV-186.**

*Automated echo:* **P5-03** (all 7 languages synthesize a decodable WAV with
`meta.language` matching and `loaded_models == ['tts']` throughout), **P5-04**
(a ~6s reference is saved, the resulting job carries `meta.cloned == True`,
and the cloned-voice output measurably differs in pitch from the
default-voice output on the identical text — proving the reference clip
flows through end to end).

## 4. (reserved — Higgs Audio v2 optional pack)

Higgs Audio v2 (the optional "rich emotional narration" pack, behind
`OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED`) is **not** one of Task 5.6's "Done
when" items and is covered by Task 5.2's own tests + **DV-185**; it is
exercised here only implicitly (its MODEL_TABLE key `tts_emotional` is part
of `config.AUDIO_STUDIO_ENGINE_KEYS`, so it participates in the same
one-engine-at-a-time swap the fix in this task generalizes).

## 5. Transcribe — timestamps + srt export

- [ ] Upload or record a spoken-word clip. Transcribe returns segments with
  correct, monotonically increasing timestamps and a full transcript, with
  language auto-detection (or an explicit language hint). Download the
  **.txt** and **.srt** exports. **DV-187, DV-189.**
- [ ] Open the source clip (or a companion video) in a real player (VLC or
  similar) with the `.srt` loaded — subtitles appear in sync with the actual
  spoken words. **DV-188.**
- [ ] Upload a real video file (mp4/mov/webm) with a speech audio track —
  its audio transcribes directly, no separate extraction step. **DV-190.**
- [ ] A genuine ~10-minute file transcribes correctly end to end (the
  task's own headline length). **DV-187.**

*Automated echo:* **P5-05** (a clip transcribes to ≥1 segment with
`end > start`, a non-empty `.txt`, a `.srt` containing the `-->` timestamp
arrow, and `loaded_models == ['stt']` — only whisper resident, ~2.5GB).

## 6. (removed — Convert Voice)

The Convert Voice tab (RVC speech and singing conversion, plus
train-a-voice) was removed on 2026-12-12 (owner decision), with its checks
(formerly P5-06/P5-07) and its rows DV-194…DV-201 (now retired). The
section number is kept so the references below stay valid.

## 7. Make Music — instrumental, sung, vocal mix

- [ ] Generate an **instrumental** from a prompt only (no lyrics) — a
  coherent, listenable track matching the prompt's genre/mood. **DV-202.**
- [ ] Generate a **sung** track from a prompt + lyrics using `[verse]`/
  `[chorus]` structure tags — intelligible sung vocals following the lyrics,
  with the tagged structure audible in the arrangement. **DV-203.**
- [ ] Use **Add my vocal**: generate a fresh instrumental, then mix a
  recorded/uploaded vocal over it (the "your own singing + generated
  backing" flow) — a natural, loudness-balanced result. **DV-202, DV-206.**
- [ ] Record the mix vocal with the browser's actual microphone (a
  compressed webm/opus clip) rather than uploading a `.wav`. **DV-208.**
- [ ] On a prior result, try **Retake** (a fresh seed), **Repaint** (a time
  range), and **Extend** — each chains correctly off the prior track.
  **DV-206, DV-361.**
- [ ] Start a 60 s song and click **Cancel** beside its bar: the page says "Stopped:
  you cancelled it. A song can't be broken off halfway, so the GPU stays busy until
  this one is finished: …". Start another song at once: it runs when the first one
  is over. **DV-318.**
- [ ] The VRAM meter reads ~8.5GB throughout (only ACE-Step resident; the card
  ~8.1–8.3GB, ~10.4GB for a second as a 60 s song decodes) and is back to
  baseline after. **DV-205.**

*Automated echo:* **P5-06** (a prompt-only request → `has_lyrics == False`,
`loaded_models == ['music']`), **P5-07** (a prompt+lyrics request with
`[verse]`/`[chorus]` tags → `has_lyrics == True`,
`structure_tags == ['[verse]', '[chorus]']`), **P5-08** (the mix flow →
`bed_source == "generated"`, `op == "mix"`, a fresh instrumental generated
then a vocal mixed over it).

## 8. Engines load on submit and swap ONE-AT-A-TIME

This is the task's own headline check: drive the whole chain **Text→Speech
→ Transcribe → Make Music** *without* leaving Audio Studio
between them, watching the server log.

- [ ] Each transition's log shows the Model Manager unloading the PREVIOUS
  engine before the NEXT one loads — never two Audio Studio engines
  resident at once. **DV-210.**
- [ ] Wait for each job to finish before the next tab's submit. A submit
  while another tab's job still runs is refused with a 503 "Busy: the Audio
  Studio music generation is still running. Try again when it finishes."
  (KI-001: a running job's engine is leased; plain wording, B8); try it once
  to see the message. **DV-295.**

*Automated echo:* **P5-09** drives exactly this sequence and asserts, from
`manager.status()["loaded_models"]`, that it is **always exactly one key**
(`['tts']` → `['stt']` → `['music']`, never a union
of two), AND independently asserts the literal
`"Audio Studio: swapping engine -- unloading [...] before loading '...'"`
log line was emitted before each of the two transitions. **The captured
log excerpt from an actual sandbox run** (`python scripts/verify_phase5.py`,
mock mode, `EXECUTION_MODE=mock`):

```
Audio Studio: swapping engine -- unloading ['tts'] before loading 'stt' (load one at a time, §5.3)
Audio Studio: swapping engine -- unloading ['stt'] before loading 'music' (load one at a time, §5.5)
```

(The first engine in the chain, XTTS, needs no swap line — nothing was
resident yet.) The MODEL_TABLE key names map to the phase's engines as:
`tts` = XTTS-v2, `stt` = faster-whisper (shared with the Knowledge Base,
`KB_STT_KEY`), `music` = ACE-Step — so this excerpt
**is** the "XTTS→whisper→ACE-Step transitions unload predecessors" the
task asks for (Transcribe/whisper included, since it is one of the four
tabs sharing the same one-engine-at-a-time rule).

On the real machine, additionally confirm the VRAM meter visibly dips to
baseline between each swap (not just the bookkeeping) — **DV-210**.

## 9. Idle unload

- [ ] Submit a Text→Speech (or any) request, then leave the machine idle
  with no further Audio Studio activity. After the service idle window
  (~5 minutes on the real machine), the resident engine unloads on its own
  — VRAM meter back to baseline with **no user action**. Server log shows
  `idle sweep: 'audio_studio' expired -- models unloaded`. **DV-191.**

*Automated echo:* **P5-10** shortens the service idle window (test-only,
`OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=3`) and confirms both the VRAM meter
returning to 0 with no further activity AND the literal idle-sweep log line.

## 10. Release VRAM returns to baseline

- [ ] With any engine resident, click **Release VRAM** in the page's top bar (not on
  the dashboard: leaving Audio Studio already unloads its engine, KI-130). The
  bar drops to baseline within seconds and `nvidia-smi` confirms the GPU
  memory is freed. **DV-184 (TTS), DV-191 (whisper), DV-205
  (ACE-Step).**

*Automated echo:* **P5-11** (synthesize → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, meter back to baseline).

## 11. Session wipe clears recordings/results

- [ ] Clone a voice, run a TTS job, a Transcribe job, and a Make Music job,
  then **leave Audio Studio** (close the tab / navigate away). The saved
  voice is gone from the library, the per-session temp folder (uploads +
  results for every tab) is gone, and a later poll of any job id 404s.
  Nothing survives a page exit. **DV-209.**
- [ ] Start a Make Music job and leave Audio Studio while it runs: the log
  shows "session wipe: cancelled the Audio Studio music generation"; ACE-Step
  finishes the call it is in (the GPU stays busy until then), and nothing
  of the song is kept (KI-002). **DV-294.**

*Automated echo:* **P5-12** (a cloned voice + a TTS job + a Transcribe job +
a Music job all exist pre-wipe — all pollable, temp uploads on disk, the
voice listed; after leaving Audio Studio the temp folder is gone, every job
poll 404s, and the cloned voice is gone from `GET /voices`).

---

## 12. Peak VRAM across the phase

`dev_phases/PHASE_5_AUDIO_STUDIO.md`'s header gave a budget of **~2–8GB**, assuming ACE-Step
under 4GB. On the card ACE-Step holds ~8.1GB, so the budget is now the 16GB card (KI-165, the
owner's answer L, 2026-12-15); the engines still never co-reside (one at a time via the Model
Manager, this task's fix). The estimates below are machine 3's measurements since then.

| Engine | MM key | Sandbox estimate | Real peak (Phase 8) |
|---|---|--:|--:|
| XTTS-v2 (Text→Speech / Clone Voice) | `tts` | 2.5 GB (5.0 before KI-165) | 2.2 GB (machine 3) |
| Higgs Audio v2 (optional pack) | `tts_emotional` | 14.0 GB | ____ GB |
| faster-whisper large-v3 (Transcribe) | `stt` | 2.5 GB | 3.5–3.8 GB (machine 3) |
| ACE-Step (Make Music) | `music` | 8.5 GB (3.5 before KI-165) | 8.34 GB, 30 s song; 10.36 GB, 60 s (machine 3) |

- [ ] `scripts/verify_phase5.py`'s own printed peak (mock: **8.50GB / 16GB
  budget**, the ACE-Step row — the highest of the three non-optional engines) is
  reproduced, and the "Real peak VRAM" column above is filled in from
  `nvidia-smi -l 1` while running §3–§7 once each in real mode, network out.
  **DV-184, DV-191, DV-205.**

*Automated echo:* **P5-13** (peak across the whole run ≤ the 16GB card; before KI-165 the
budget was 8GB).

---

## Exit criteria

- [ ] `scripts/verify_phase5.py` → **PASS (13 passed, 0 failed)** in **real**
  mode with the network out (**DV-209**).
- [ ] Every manual box above ticked (the per-task rows they cite —
  the live ones among DV-180…DV-208, plus DV-209…DV-210 from this task, DV-294,
  DV-295, DV-318 and DV-361).
- [ ] The committed VRAM table (§12) has its "Real peak VRAM" column filled
  in from the production machine.
- [ ] The engine-swap log excerpt (§8) is reproduced on the real machine with
  the real engines, confirming the same unload-before-load ordering.
- [ ] Committed and tagged **`phase-5-complete`**
  (`dev_phases/PHASE_5_AUDIO_STUDIO.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase5.py` (mock mode)
> prints `PHASE 5 OFFLINE VERIFY: PASS (13 passed, 0 failed / 13 checks)` and
> reports **peak VRAM 8.50GB / 16GB budget** — proving all 7 TTS languages,
> Clone Voice, Transcribe with timestamps + srt, all three Make Music flows, the full one-engine-at-a-time
> swap chain (log-verified), idle unload, Release VRAM, and the session
> wipe, end to end, offline. The real-engine / real-audio-quality / real-
> VRAM / real-browser / cable-out confirmations are **DV-180…DV-210** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
