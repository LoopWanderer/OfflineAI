# Verify Phase 5 — Audio Studio offline checklist

The phase-closing acceptance test for **Phase 5 — Audio Studio** (Text→Speech
/ Transcribe / Clone Voice / Convert Voice / Make Music). Run it on the
**production-spec machine** (Windows, 16 GB NVIDIA card) with the **network
cable physically out**, after `docs/VERIFY_PHASE0.md` through
`VERIFY_PHASE4.md` are green. When every box below is ticked, Phase 5 is
done.

> **What Phase 5 delivers (the thing under test):** all speech and music in
> one product (`dev_phases/PHASE_5_AUDIO_STUDIO.md`) — **XTTS-v2** as the
> single voice engine (text→speech in all 7 languages + zero-shot cloning
> from a ~6s reference), **faster-whisper large-v3** transcription
> (timestamps, language auto-detect, `.txt`/`.srt` export, reusing the
> Phase-0 Knowledge-Base whisper integration), **RVC** voice/singing
> conversion (a Speech/Singing toggle switching the pitch-extraction
> profile, plus train-a-voice), and **ACE-Step** music generation
> (instrumental, text+lyrics→sung, reference-voice approximation, and the
> "your singing + generated backing" mix, plus retake/repaint/extend). Every
> engine loads lazily on submit through the Model Manager and the phase's own
> header states the rule plainly: **"one engine at a time"** — XTTS (~4–6GB),
> whisper (~2–3GB), RVC (~4GB), and ACE-Step (<4GB) must never co-reside on
> the 16GB card.
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 5 → Offline verify";
> `dev_phases/PHASE_5_AUDIO_STUDIO.md` Task 5.6's own "Done when": *network
> disconnected — TTS in all 7 languages; clone from 6s and synthesize;
> transcribe with timestamps + srt; speech AND singing conversion; music
> (instrumental, sung, vocal mix); engines load on submit and swap
> one-at-a-time (verify from Model Manager logs that XTTS→RVC→ACE
> transitions unload predecessors); idle unloads; Release VRAM → baseline;
> session wipe clears recordings/results.*

> **A real gap this task found and fixed.** Tasks 5.2–5.5 each acquire their
> own engine correctly, but all five Audio Studio tabs share **one product
> id** (`AUDIO_STUDIO_PRODUCT_ID = "audio_studio"`). The Model Manager's
> ordinary one-**product**-at-a-time rule only fires when a *different*
> product acquires models — it does **not** fire when the same product
> switches from one of its own engines to another. Before this task, only
> `tts.acquire_engine` (XTTS ↔ Higgs) checked for a resident *sibling engine*
> and swapped it out first; `stt.acquire`, `voice_convert.acquire_conversion`,
> and `music.acquire` did not, so calling Transcribe after Text→Speech left
> **both** `tts` and `stt` resident at once (confirmed empirically before the
> fix: `loaded_models == ['tts', 'stt']`, 7.5GB). This was already flagged as
> an open design question in `docs/DEFERRED_VERIFICATION.md` **DV-192**
> ("decide whether … requires an explicit swap … before Phase 9
> acceptance"). This task resolves it: `config.AUDIO_STUDIO_ENGINE_KEYS`
> lists all four MODEL_TABLE keys Audio Studio's own engines occupy
> (`tts`, `tts_emotional`, `stt`, `voice_conversion`, `music`), and each of
> `tts.acquire_engine` / `stt.acquire` / `voice_convert.acquire_conversion` /
> `music.acquire` now checks that full set for a resident sibling and calls
> `manager.unload_product(product_id)` before acquiring — generalizing the
> XTTS↔Higgs pattern to the whole tab set. §11 below is the log excerpt
> proving the fix.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase5.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real** in mock mode — every routing / Model-Manager / idle-policy /
> session / engine-swap code path executes, including the **service-policy
> lazy-load/unload**, the **one-engine-at-a-time swap** (this task's fix),
> the **idle sweep**, and the **VRAM accounting**. Only each engine's
> *output* is mocked: XTTS/Higgs/RVC/ACE-Step each write a deterministic
> placeholder WAV keyed on their real inputs (language/voice/text,
> source+model+mode+transpose, prompt+lyrics+seed) so two different requests
> can be told apart by pitch, and whisper fabricates timestamped segments
> from the real probed clip duration. So a green run here proves the
> **plumbing, the swap ORDER, the idle-unload MECHANISM, and the VRAM
> accounting** — not real speech/singing/music quality or real gigabytes.
> Everything that needs the real XTTS-v2/whisper/RVC/ACE-Step weights, real
> audio quality, a browser, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (Phase-5 rows **DV-180…DV-208** from Tasks
> 5.1–5.5, plus this task's **DV-209…DV-210**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

- [ ] **Phases 0–4 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-5 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` overrides for
  `tts` + `whisper` + `rvc` + `music`) so real XTTS-v2 / faster-whisper /
  RVC / ACE-Step are used. *(In the sandbox this stays `mock`; the checklist
  still runs, proving plumbing + orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable and
  disable Wi-Fi **before** running the checklist. **DV-209.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase5.py`. It boots
Audio Studio in-process, drives **all 7 TTS languages**, **Clone Voice from a
~6s reference**, **Transcribe**, **Speech + Singing conversion**, **all three
Make Music flows**, the **full engine-swap chain**, an **idle unload**,
**Release VRAM**, and a **session wipe**, and prints **PASS / FAIL per item**.

```bat
python scripts\verify_phase5.py
```

- [ ] The script finishes with **`PHASE 5 OFFLINE VERIFY: PASS (15 passed, 0
  failed / 15 checks)`** and exit code 0. **DV-209.**

The 15 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P5-01 | Offline environment | §0 | DV-209 |
| P5-02 | Opening Audio Studio loads no model (all 5 tabs) | §2 | — |
| P5-03 | Text→Speech: all 7 languages synthesize, only XTTS resident | §3 | DV-181 |
| P5-04 | Clone Voice: save a ~6s reference, synthesize with it (audibly differs from default) | §4 | DV-182, DV-186 |
| P5-05 | Transcribe: timestamps + `.srt`/`.txt` export, only whisper resident | §5 | DV-187, DV-188, DV-189, DV-190 |
| P5-06 | Convert Voice: SPEECH conversion, only RVC resident | §6 | DV-194 |
| P5-07 | Convert Voice: SINGING conversion (tuned index rate, different pitch than Speech) | §6 | DV-195 |
| P5-08 | Make Music: instrumental (prompt only) | §7 | DV-202 |
| P5-09 | Make Music: sung (lyrics + `[verse]`/`[chorus]` tags) | §7 | DV-203 |
| P5-10 | Make Music: vocal mix (generate instrumental, mix user vocal over it) | §7 | DV-202, DV-206, DV-208 |
| P5-11 | Engines swap ONE-AT-A-TIME across the whole chain, log-verified | §8 | DV-210 |
| P5-12 | Idle unload frees a resident engine with no activity | §9 | DV-191 |
| P5-13 | Release VRAM → baseline | §10 | DV-184, DV-191, DV-196, DV-205 |
| P5-14 | Session wipe clears the voice library + every job + temp uploads/results | §11 | DV-209 |
| P5-15 | Peak VRAM stayed within the Phase-5 budget (~2–8GB, never stacked) | §12 | DV-184, DV-191, DV-196, DV-205 |

The remaining sections are the **human eyeball** checks the script cannot
make (the synthesized speech actually sounds like the target language and
the cloned voice, the converted clip actually sounds like the target singer,
the generated music is actually listenable, a real webcam/mic round-trip)
plus the exact per-item expectations. Tick each after you observe it.

---

## 2. Opening Audio Studio loads no model

- [ ] Open `http://127.0.0.1:8000/pages/audio_studio.html`. All five tabs
  (Text→Speech, Transcribe, Clone Voice, Convert Voice, Make Music) render
  with the VRAM meter at baseline until a tab's form is submitted.

*Automated echo:* **P5-02** (`POST /api/products/audio_studio/activate` →
`loaded_models: []`, `estimated_vram_gb: 0`).

## 3. Text→Speech — all 7 languages, Clone Voice from a ~6s reference

- [ ] On Text→Speech, synthesize one sentence in each of the 7 languages
  (en/es/fr/de/ru/zh/ja). Each produces a natural, intelligible clip in that
  language, with the VRAM meter rising to ~4–6GB (only XTTS resident) and
  back to baseline once released. **DV-181, DV-184.**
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

## 6. Convert Voice — Speech AND Singing conversion

- [ ] Import (or use a bundled) RVC voice model `.pth` (+ optional
  `.index`). Convert a **speech** clip in Speech mode — clean, intelligible
  output in the target voice's timbre. **DV-194.**
- [ ] Convert a **sung** clip in Singing mode (RMVPE + the tuned higher
  index rate — the risk register's "singing pitch" row) — the output tracks
  the melody without muted/off-pitch artefacts, and audibly binds closer to
  the target voice than the same clip converted in Speech mode. **DV-195.**
- [ ] The VRAM meter rises to ~4GB during conversion (only RVC resident) and
  back to baseline after. **DV-196.**

*Automated echo:* **P5-06** (Speech mode: `sub_mode == "speech"`,
`index_rate == 0.5`, `loaded_models == ['voice_conversion']`), **P5-07**
(Singing mode on the identical source+model: `sub_mode == "singing"`,
`index_rate == 0.75 > speech's 0.5`, and the converted audio measurably
differs in pitch from the Speech-mode conversion of the same source).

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
  **DV-206.**
- [ ] The VRAM meter stays <4GB throughout (only ACE-Step resident) and back
  to baseline after. **DV-205.**

*Automated echo:* **P5-08** (a prompt-only request → `has_lyrics == False`,
`loaded_models == ['music']`), **P5-09** (a prompt+lyrics request with
`[verse]`/`[chorus]` tags → `has_lyrics == True`,
`structure_tags == ['[verse]', '[chorus]']`), **P5-10** (the mix flow →
`bed_source == "generated"`, `op == "mix"`, a fresh instrumental generated
then a vocal mixed over it).

## 8. Engines load on submit and swap ONE-AT-A-TIME

This is the task's own headline check: drive the whole chain **Text→Speech
→ Transcribe → Convert Voice → Make Music** *without* leaving Audio Studio
between them, watching the server log.

- [ ] Each transition's log shows the Model Manager unloading the PREVIOUS
  engine before the NEXT one loads — never two Audio Studio engines
  resident at once. **DV-210.**

*Automated echo:* **P5-11** drives exactly this sequence and asserts, from
`manager.status()["loaded_models"]`, that it is **always exactly one key**
(`['tts']` → `['stt']` → `['voice_conversion']` → `['music']`, never a union
of two), AND independently asserts the literal
`"Audio Studio: swapping engine -- unloading [...] before loading '...'"`
log line was emitted before each of the three transitions. **The captured
log excerpt from an actual sandbox run** (`python scripts/verify_phase5.py`,
mock mode, `EXECUTION_MODE=mock`):

```
Audio Studio: swapping engine -- unloading ['tts'] before loading 'stt' (load one at a time, §5.3)
Audio Studio: swapping engine -- unloading ['stt'] before loading 'voice_conversion' (load one at a time, §5.4)
Audio Studio: swapping engine -- unloading ['voice_conversion'] before loading 'music' (load one at a time, §5.5)
```

(The first engine in the chain, XTTS, needs no swap line — nothing was
resident yet.) The MODEL_TABLE key names map to the phase's engines as:
`tts` = XTTS-v2, `stt` = faster-whisper (shared with the Knowledge Base,
`KB_STT_KEY`), `voice_conversion` = RVC, `music` = ACE-Step — so this excerpt
**is** the "XTTS→whisper→RVC→ACE-Step transitions unload predecessors" the
task asks for (Transcribe/whisper included, since it is one of the five
tabs sharing the same one-engine-at-a-time rule).

On the real machine, additionally confirm the VRAM meter visibly dips to
baseline between each swap (not just the bookkeeping) — **DV-210**.

## 9. Idle unload

- [ ] Submit a Text→Speech (or any) request, then leave the machine idle
  with no further Audio Studio activity. After the service idle window
  (~5 minutes on the real machine), the resident engine unloads on its own
  — VRAM meter back to baseline with **no user action**. Server log shows
  `idle sweep: 'audio_studio' expired -- models unloaded`. **DV-191.**

*Automated echo:* **P5-12** shortens the service idle window (test-only,
`OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=3`) and confirms both the VRAM meter
returning to 0 with no further activity AND the literal idle-sweep log line.

## 10. Release VRAM returns to baseline

- [ ] With any engine resident, click **Release VRAM** on the dashboard. The
  bar drops to baseline within seconds and `nvidia-smi` confirms the GPU
  memory is freed. **DV-184 (TTS), DV-191 (whisper), DV-196 (RVC), DV-205
  (ACE-Step).**

*Automated echo:* **P5-13** (synthesize → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, meter back to baseline).

## 11. Session wipe clears recordings/results

- [ ] Clone a voice, run a TTS job, a Transcribe job, and a Make Music job,
  then **leave Audio Studio** (close the tab / navigate away). The saved
  voice is gone from the library, the per-session temp folder (uploads +
  results for every tab) is gone, and a later poll of any job id 404s.
  Nothing survives a page exit. **DV-209.**

*Automated echo:* **P5-14** (a cloned voice + a TTS job + a Transcribe job +
a Music job all exist pre-wipe — all pollable, temp uploads on disk, the
voice listed; after leaving Audio Studio the temp folder is gone, every job
poll 404s, and the cloned voice is gone from `GET /voices`).

---

## 12. Peak VRAM across the phase

Per `dev_phases/PHASE_5_AUDIO_STUDIO.md`'s own header — VRAM budget
**~2–8GB**, the four engines never co-resident (one at a time via the Model
Manager, this task's fix).

| Engine | MM key | Sandbox estimate | Real peak (Phase 8) |
|---|---|--:|--:|
| XTTS-v2 (Text→Speech / Clone Voice) | `tts` | 5.0 GB | ____ GB |
| Higgs Audio v2 (optional pack) | `tts_emotional` | 14.0 GB | ____ GB |
| faster-whisper large-v3 (Transcribe) | `stt` | 2.5 GB | ____ GB |
| RVC conversion (Convert Voice) | `voice_conversion` | 4.0 GB | ____ GB |
| ACE-Step (Make Music) | `music` | 3.5 GB | ____ GB |

- [ ] `scripts\verify_phase5.py`'s own printed peak (mock: **5.00GB / 8GB
  budget**, the XTTS row — the highest of the four non-optional engines) is
  reproduced, and the "Real peak VRAM" column above is filled in from
  `nvidia-smi -l 1` while running §3–§7 once each in real mode, network out.
  **DV-184, DV-191, DV-196, DV-205.**

*Automated echo:* **P5-15** (peak across the whole run ≤ the 8GB budget,
flagging that no two engines ever co-reside).

---

## Exit criteria

- [ ] `scripts\verify_phase5.py` → **PASS (15 passed, 0 failed)** in **real**
  mode with the network out (**DV-209**).
- [ ] Every manual box above ticked (the per-task rows they cite —
  DV-180…DV-208, plus DV-209…DV-210 from this task).
- [ ] The committed VRAM table (§12) has its "Real peak VRAM" column filled
  in from the production machine.
- [ ] The engine-swap log excerpt (§8) is reproduced on the real machine with
  the real engines, confirming the same unload-before-load ordering.
- [ ] Committed and tagged **`phase-5-complete`**
  (`dev_phases/PHASE_5_AUDIO_STUDIO.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase5.py` (mock mode)
> prints `PHASE 5 OFFLINE VERIFY: PASS (15 passed, 0 failed / 15 checks)` and
> reports **peak VRAM 5.00GB / 8GB budget** — proving all 7 TTS languages,
> Clone Voice, Transcribe with timestamps + srt, Speech AND Singing
> conversion, all three Make Music flows, the full one-engine-at-a-time
> swap chain (log-verified), idle unload, Release VRAM, and the session
> wipe, end to end, offline. The real-engine / real-audio-quality / real-
> VRAM / real-browser / cable-out confirmations are **DV-180…DV-210** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
