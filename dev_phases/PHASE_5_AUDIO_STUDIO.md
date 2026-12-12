# Phase 5 — Audio Studio

> **Scope note (2026-12-12):** Convert Voice (RVC, Task 5.4) was removed on 2026-12-12 (owner decision). Audio Studio has four tabs: Text→Speech, Transcribe, Clone Voice, Make Music; Phase 5 verify has 13 checks. The tasks below are kept as the record of what was built.

> All speech and music in one product: XTTS-v2 as the single voice engine (TTS + ~6s voice cloning, all 7 languages), faster-whisper transcription, RVC voice/singing conversion, ACE-Step music generation. Higgs Audio v2 is an optional emotional-narration pack. Atelier (Phase 6) depends on this phase's engines.
>
> Reference: `01_PROJECT_DESIGN.md` §5 "Audio Studio"; `02_DEVELOPMENT_PLAN.md` "Phase 5" + risk rows (Higgs heaviness, singing pitch).

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** the Audio Studio tile opens tabs — Text→Speech / Transcribe / Clone Voice / Convert Voice / Make Music — all functional offline, models loading on submit and unloading per the service policy.

**Prerequisites:** Phase 0 (Model Manager, sessions; whisper already integrated for the KB). Downloads: `coqui/XTTS-v2`, RVC (Retrieval-based-Voice-Conversion-WebUI), `ace-step/ACE-Step-1.5` + `ACE-Step/ACE-Step-v1-3.5B`; optional `bosonai/higgs-audio-v2-*`.

**VRAM budget:** ~2–8GB (XTTS ~4–6GB; whisper ~2–3GB; RVC ~4GB; ACE-Step <4GB; one engine at a time via the Model Manager).

---

## Task 5.1 — Audio Studio page + tab shell
**What:** `frontend/pages/audio_studio.html` with the five tabs, shared audio components (recorder via getUserMedia, uploader, waveform-less simple player, download), and `service.py` router stubs.
**Files:** `frontend/pages/audio_studio.html`, `frontend/js/audio_studio.js`, `backend/products/audio_studio/service.py`.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §5, especially §5.4 UX. Build the Audio Studio shell: five tabs — Text→Speech, Transcribe, Clone Voice, Convert Voice, Make Music — each with its form pane and a results area using a shared audio player component (HTML5 `<audio>`, download button). Include a reusable microphone recorder component (getUserMedia → webm/wav upload) used by Clone Voice, Convert Voice, and later Atelier. `backend/products/audio_studio/service.py` as a router with stub endpoints per tab, mounted in `main.py`. No model loads on open; resource meter + exit-wipe included. Plain HTML/CSS/JS, all assets local.
**Done when:** tabs render, recorder records and uploads, stubs respond, VRAM flat.

## Task 5.2 — TTS + voice cloning (XTTS-v2) ⭐
**What:** `tts.py` — the single voice engine: text→speech in all 7 languages with built-in voices, and cloning from a ~6-second reference clip; in-process Model Manager loading; optional Higgs pack behind a flag.
**Files:** `backend/products/audio_studio/tts.py`, Text→Speech + Clone Voice tab wiring.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §5.3 ("XTTS-v2 — plain narration and voice cloning everywhere; all 7 languages") and Appendix C (XTTS non-commercial — fine for personal use). Implement `backend/products/audio_studio/tts.py`: (1) load XTTS-v2 in-process via the Model Manager (service policy, ~4–6GB); (2) `POST /api/audio_studio/tts` — `{text, language (en/es/fr/de/ru/zh/ja), speaker (built-in id OR reference clip id)}` → wav; chunk long text at sentence boundaries and concatenate so multi-page narration works; (3) voice cloning — `POST /api/audio_studio/clone` accepts a ~6s reference recording/upload, stores the reference in the session voice library (session-scoped, wiped on exit; plus an explicit "save voice to disk" export/import so a cloned voice can be reused across restarts by re-uploading), and any TTS call can use it; (4) expose `synthesize(text, lang, voice) -> wav_path` as a clean internal API — Atelier's Language Teacher, Acting Coach, and Storyforge will import it in Phase 6; (5) OPTIONAL, behind a config flag + weights-present check: Higgs Audio v2 as the "rich emotional narration" alternative, load-one-at-a-time (Model Manager must swap XTTS out first). Wire both tabs. Manual test: one sentence in each of the 7 languages + a clone from my 6s recording.
**Done when:** all 7 languages synthesize; a cloned voice sounds like the reference; long text works via chunking; the internal `synthesize()` API is documented; Higgs (if enabled) swaps correctly.

## Task 5.3 — Transcription tab
**What:** `stt.py` — faster-whisper large-v3 transcription of uploads/recordings with timestamps, language auto-detect, and txt/srt export. Mostly reuse of the Phase-0 KB transcription path, surfaced as a user feature.
**Files:** `backend/products/audio_studio/stt.py`, Transcribe tab wiring.
**Model · Effort:** Claude Sonnet 5 · `high` **[parallel-ok after 5.1]**
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §5.2/§5.3 (faster-whisper large-v3). Implement `backend/products/audio_studio/stt.py` reusing the whisper integration built for the Knowledge Base in Phase 0 (same model instance/manager registration — do not duplicate loaders): `POST /api/audio_studio/transcribe` accepts audio (mp3/wav/m4a) or video (extract audio track) uploads or a mic recording, returns segments with timestamps + full text, with language auto-detection and an optional language hint. Frontend: progress, transcript view with clickable timestamps (seeks the player), export as .txt and .srt. Async job for long files.
**Done when:** a 10-minute file transcribes with correct timestamps; srt export loads in a video player; whisper unloads after idle.

## Task 5.4 — Voice / singing conversion (RVC)
> **Removed 2026-12-12 (owner decision):** the Convert Voice tab, `voice_convert.py`, train-a-voice and the RVC downloads. Audio Studio now has four tabs. The task below is kept as history.

**What:** `voice_convert.py` — RVC conversion with the Speech/Singing toggle (singing uses RMVPE pitch extraction + tuned index per the risk register), use-a-pretrained-voice and **train-a-voice** (downloadable voice model) flows.
**Files:** `backend/products/audio_studio/voice_convert.py`, Convert Voice tab wiring.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — RVC integration + training orchestration is the fiddliest audio task.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §5.2/§5.3/§5.4 (RVC; "Speech / Singing toggle; use-pretrained or train-a-voice (downloadable voice model)") and the risk row "singing pitch (RMVPE + tuned index)". Implement `backend/products/audio_studio/voice_convert.py` wrapping the RVC project offline: (1) conversion — input recording/upload + a target voice model (`.pth` + index) → converted audio; the Speech/Singing toggle switches pitch-extraction settings (RMVPE for singing, appropriate f0 method + transpose control for speech) and index rate; (2) a voice-model library folder with bundled/pretrained models plus user-imported ones; (3) train-a-voice — orchestrate RVC training on a user dataset (10+ min of clean audio) as a long-running exclusive-GPU job (same pattern as the Phase-2 FluxGym trainer: Model Manager lock, progress parsing, big "run overnight" notice), producing a downloadable `.pth` + index; (4) tab UI: toggle, voice picker, pitch/transpose slider, convert; a Training sub-pane. Document RVC's offline install (it's a repo, not a pip package) for the bundle. Manual test: one speech conversion + one singing conversion with a pretrained voice.
**Done when:** both conversion modes produce clean output; a (short) training run completes and its model converts; VRAM ~4GB during conversion.

## Task 5.5 — Music generation (ACE-Step)
**What:** `music.py` — ACE-Step music: text→music, text+lyrics→sung, +reference-voice approximation, and the "your singing + generated backing" flow (generate instrumental → mix user vocal), plus ACE-Step's edit ops (repaint, retake, extend, duration, tags).
**Files:** `backend/products/audio_studio/music.py`, Make Music tab wiring.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §5.3's music sentence in full — ACE-Step covers: text→music; text+lyrics→sung vocals; +reference voice (approximate); "your own singing + generated backing" implemented as generate-instrumental-then-mix-your-vocal; plus lyrics tags, duration control, reference audio, repaint, retake, edit, extend. Implement `backend/products/audio_studio/music.py` wrapping ACE-Step (ACE-Step-1.5 / v1-3.5B) offline via the Model Manager (<4GB): (1) `POST /api/audio_studio/music` — `{prompt/tags, lyrics (optional, with structure tags like [verse]/[chorus]), duration, reference_audio (optional), seed}` → audio; (2) the mix flow — generate an instrumental from the prompt, then mix an uploaded/recorded user vocal over it (simple alignment: user chooses vocal start offset; loudness-normalize and mix with pydub/ffmpeg); (3) iterative ops on a previous result where ACE-Step supports them: retake (new seed), repaint (regenerate a time range), extend; (4) tab UI: prompt + lyrics editor with tag hints, duration, generate, result player with Retake/Repaint/Extend buttons, and the "add my vocal" mixer sub-pane. Manual test: instrumental, sung-with-lyrics, and one mix.
**Done when:** all three headline flows produce listenable results; iterative ops work on a prior result; VRAM <4GB.

## Task 5.6 — Phase 5 offline verification
**What:** phase-closing checklist + script.
**Model · Effort:** Claude Sonnet 5 · `low`
**Prompt:**
> Per `02_DEVELOPMENT_PLAN.md` "Phase 5 → Offline verify", write `docs/VERIFY_PHASE5.md` + `scripts/verify_phase5.py`: network disconnected — TTS in all 7 languages; clone from 6s and synthesize; transcribe with timestamps + srt; speech AND singing conversion; music (instrumental, sung, vocal mix); engines load on submit and swap one-at-a-time (verify from Model Manager logs that XTTS→RVC→ACE transitions unload predecessors); idle unloads; Release VRAM → baseline; session wipe clears recordings/results.
**Done when:** all green offline; engine-swap log excerpt committed in the doc.

---

## Phase exit criteria
- Tasks 5.1–5.6 done; verification green; tagged `phase-5-complete`.
- `tts.synthesize()`, `stt.transcribe()`, and `music.generate()` are stable internal APIs — Phase 6 imports them.
