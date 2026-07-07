# Verify Phase 4 — Image-to-3D + rPPG offline checklist

The phase-closing acceptance test for **Phase 4 — Image Studio → Image-to-3D +
rPPG modes**. Run it on the **production-spec machine** (Windows, 16 GB NVIDIA
card) with the **network cable physically out**, after `docs/VERIFY_PHASE0.md`
through `VERIFY_PHASE3.md` are green. When every box below is ticked, Phase 4
is done.

> **What Phase 4 delivers (the thing under test):** two small, INDEPENDENT
> additions to Image Studio — "a good breather after Phase 3"
> (`dev_phases/PHASE_4_IMAGE3D_RPPG.md`):
>
> - **Image-to-3D (TripoSR, ~6GB, service policy):** a single object photo →
>   BiRefNet background removal → TripoSR reconstruction → a downloadable
>   `.glb`/`.obj` mesh + an interactive **turntable** rendered by a **locally
>   bundled three.js** (no CDN — works offline), with a visible single-object
>   limitation note.
> - **rPPG heart-rate (rPPG-Toolbox POS on CPU, 0GB):** a 20–30s face clip
>   (recorded via `getUserMedia` or uploaded) → MediaPipe forehead/cheek ROI →
>   the POS algorithm → an estimated **BPM + pulse waveform**, gated by
>   signal-quality checks so a bad clip returns an honest **"unreliable"**
>   result instead of a bogus number — framed throughout as
>   **wellness/novelty, NOT medical**.
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 4 — Image Studio → Image-to-3D +
> rPPG modes" (Offline verify + VRAM budget); `dev_phases/PHASE_4_IMAGE3D_RPPG.md`
> Task 4.3's own "Done when": *network disconnected — Image-to-3D produces mesh
> + turntable; rPPG produces BPM on the good clip and the unreliable path on
> the bad clip; disclaimers present; TripoSR unloads on exit; Release VRAM →
> baseline; three.js (if used) loads from the local bundle with zero network
> requests.*

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase4.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real in mock mode** — every routing / Model-Manager / idle-policy /
> job / session code path executes, including the **service-policy
> lazy-load/unload**, the **signal-quality gate logic**, and the **VRAM
> accounting**; video decode (opencv), the ROI trace, the POS algorithm, and
> the matplotlib waveform run on **real pixels** from synthetic clips. Only
> TripoSR's mesh *reconstruction* (a placeholder UV-sphere instead of the real
> network — MediaPipe FaceMesh's landmark precision is the analogous rPPG
> substitution) and the VRAM *numbers* (the Model Manager's `MODEL_TABLE`
> estimates, not a `pynvml` reading) are mocked. So a green run here proves the
> **plumbing, the lazy-load/unload/service-policy orchestration, the
> quality-gate logic, and the VRAM accounting** — not mesh quality, ROI
> landmark precision, or real gigabytes. Everything that needs the real
> TripoSR weights, MediaPipe, a browser's Network panel, or `nvidia-smi` is
> registered in `docs/DEFERRED_VERIFICATION.md` (Phase-4 rows **DV-166…DV-175**
> from Tasks 4.1/4.2, plus this task's **DV-176…DV-178**) and confirmed by
> re-running this exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

- [ ] **Phases 0–3 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-4 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` overrides for
  `triposr` + `rppg`) so real `stabilityai/TripoSR` weights and (optionally)
  real MediaPipe FaceMesh are used. *(In the sandbox this stays `mock`; the
  checklist still runs, proving plumbing + orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable and
  disable Wi-Fi **before** running the checklist. **DV-176.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase4.py`. It boots
Image Studio in-process, drives **Image-to-3D on 3 object photos** then **rPPG
on a steady clip + a deliberately moving clip**, and prints **PASS / FAIL per
item**.

```bat
python scripts\verify_phase4.py
```

- [ ] The script finishes with **`PHASE 4 OFFLINE VERIFY: PASS (13 passed, 0
  failed / 13 checks)`** and exit code 0. **DV-176.**

The 13 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P4-01 | Offline environment | §0 | DV-176 |
| P4-02 | Opening Image Studio loads no model | §2 | — |
| P4-03 | Image-to-3D: 3 object photos → mesh + turntable poster, ~6GB (only `image_to_3d` resident), single-object note | §3 | DV-166/DV-167/DV-168 |
| P4-04 | Turntable: local three.js bundle, zero network requests (structural) | §3 | DV-169 |
| P4-05 | TripoSR unloads on leaving Image Studio → baseline | §3 | DV-167 |
| P4-06 | Opening rPPG loads nothing | §4 | — |
| P4-07 | rPPG: a **steady** clip → plausible BPM + waveform | §4 | DV-171/DV-174 |
| P4-08 | rPPG: a **moving** clip → the unreliable-result path | §4 | DV-174 |
| P4-09 | Both mandatory disclaimers present on every rPPG job | §4 | — |
| P4-10 | rPPG: zero VRAM throughout (CPU only) | §4 | DV-175 |
| P4-11 | Release VRAM → baseline | §5 | DV-167 |
| P4-12 | Session wipe clears image_3d + rppg uploads/results | §6 | DV-176 |
| P4-13 | Peak VRAM stayed within the Phase-4 budget (~0–6GB) | §7 | DV-167/DV-175 |

The remaining sections are the **human eyeball** checks the script cannot make
(the mesh recognizably matches the photographed object, the turntable orbits
smoothly in a real browser, the webcam capture round-trip) plus the exact
per-item expectations. Tick each after you observe it. **DV-177.**

---

## 2. Opening Image Studio loads no model

- [ ] Open `http://127.0.0.1:8000/pages/image_studio.html`, choose
  **Image-to-3D** (or **rPPG**). The pane renders (upload/record controls,
  the single-object note / the wellness disclaimers) with the VRAM meter at
  baseline until a photo/clip is submitted.

*Automated echo:* **P4-02**/**P4-06** (`POST /api/products/image_studio/activate`
→ `loaded_models: []`, `estimated_vram_gb: 0`).

## 3. Image-to-3D — mesh + turntable, single-object note, service-policy VRAM

- [ ] Upload a **single-object, head-on photo** (per the visible note: "Works
  best on single objects photographed head-on — full scenes are out of
  scope."). The pipeline runs BiRefNet removal → TripoSR reconstruction and
  returns a **downloadable `.glb`/`.obj` mesh** whose geometry recognizably
  matches the photographed object (not a placeholder sphere — real weights
  only). **DV-166/DV-168.**
- [ ] The **VRAM meter rises to ~6GB** during reconstruction with **nothing
  else resident** (BiRefNet removal, ~1GB, unloads first — service policy).
  **DV-167.**
- [ ] The **interactive turntable** renders the mesh and auto-rotates /
  orbits smoothly in the browser (open the DevTools **Network** panel with the
  cable OUT: only local `/js/vendor/three/…` 200s, no external host, no fetch
  of the mesh itself). **DV-169.**
- [ ] Repeat with 2 more object photos (3 total, the task's "manual test with
  3 object photos") — each succeeds the same way.
- [ ] Download the `.glb` and the `.obj`; open the `.glb` in the Khronos glTF
  Validator (or Windows "3D Viewer") and the `.obj` in Blender — both load
  without errors. **DV-170.**

*Automated echo:* **P4-03** (3 photos → each produces a structurally-valid GLB
+ OBJ + poster via `mesh_export.parse_glb`, `loaded_models == ['image_to_3d']`
at exactly 6.0GB, the single-object note on every job's meta, and the
"TripoSR resident … service policy, nothing else co-resident" log line),
**P4-04** (the three.js bundle files exist locally, the page references only
`/js/vendor/three/*` with no CDN string, and the viewer parses the GLB via
`GLTFLoader.parse()` on an in-memory `ArrayBuffer` — the structural
precondition for the real zero-network browser observation), **P4-05**
(leaving Image Studio unloads TripoSR — `loaded_models == []`, VRAM back to
0 — confirmed from the literal "'unloaded' TripoSR" log line).

## 4. rPPG — good clip, bad clip, both disclaimers, zero VRAM

- [ ] Record (or upload) a **20–30s steady, well-lit** face clip. The pipeline
  traces the forehead/cheek ROI (MediaPipe FaceMesh landmarks in real mode)
  and runs the POS algorithm, returning a **plausible resting BPM** (~50–90)
  with a **clean, periodic pulse waveform** plot. **DV-171/DV-174.**
- [ ] Record (or upload) a **deliberately shaky/moving** clip. Instead of a
  bogus number, the result is the honest **"unreliable — retry with steady
  lighting and stillness"** path (`reliable == false`, `bpm == null`).
  **DV-174.**
- [ ] Both mandatory notices are visible on **every** result, reliable or not:
  **"Wellness/novelty feature — NOT a medical device. Do not use it for any
  medical purpose or decision."** and the lighting/motion/**skin-tone**
  sensitivity caveat.
- [ ] The **VRAM meter never moves** during either estimate (rPPG is CPU-only,
  `MODEL_TABLE` key `rppg` = 0GB). **DV-175.**

*Automated echo:* **P4-07** (a steady synthetic clip with an embedded ~72 BPM
pulse → `reliable == true`, BPM inside `[RPPG_MIN_BPM, RPPG_MAX_BPM]`, a
real, non-trivial matplotlib waveform PNG), **P4-08** (the same clip
jittered frame-to-frame → `reliable == false`, `bpm == null`, the reason
names the cause plus the "retry with steady lighting and stillness"
guidance), **P4-09** (both notices present verbatim on both jobs' own
`meta.notices`, not just the config defaults), **P4-10** (after both
estimates, `loaded_models == ['rppg']`, `estimated_vram_gb == 0.0`, meter
flat throughout).

## 5. Release VRAM returns to baseline

- [ ] With TripoSR resident (~6GB) from a reconstruction, click **Release
  VRAM** on the dashboard. The bar drops to baseline within seconds and
  `nvidia-smi` confirms the GPU memory is freed. **DV-167.**

*Automated echo:* **P4-11** (reconstruct → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, meter back to baseline).

## 6. Session wipe clears both modes' uploads/results

- [ ] Run one reconstruction and one estimate, then **leave Image Studio**
  (close the tab / navigate away). The per-session temp folder (uploads +
  results for both modes) is gone, and a later poll of either job id 404s.
  Nothing survives a page exit. **DV-176.**

*Automated echo:* **P4-12** (a mesh job and an rPPG job both exist pre-wipe;
after leaving the product the temp folder is gone and both job polls 404).

---

## 7. Peak VRAM across the phase

Per `02_DEVELOPMENT_PLAN.md` "Phase 4" — VRAM budget **~0–6GB**, the two modes
never co-resident (TripoSR ~6GB alone; rPPG 0GB alone; nothing stacks).

| Mode | MM key | Base-indep | Sandbox estimate | Real peak (Phase 8) |
|---|---|:--:|--:|--:|
| Image-to-3D (TripoSR reconstruction) | `image_to_3d` | no (service policy) | 6.0 GB | ____ GB |
| Image-to-3D (BiRefNet removal pre-pass) | `image_removebg` | **yes** | 1.0 GB | ____ GB |
| rPPG (POS estimate) | `rppg` | **yes** (CPU, 0GB) | 0.0 GB | ____ GB |

- [ ] `scripts\verify_phase4.py`'s own printed peak (mock: **6.00GB / 6GB
  budget**) is reproduced, and the "Real peak VRAM" column above is filled in
  from `nvidia-smi -l 1` while running §3–§4 once each in real mode, network
  out. **DV-167/DV-175.**

*Automated echo:* **P4-13** (peak across the whole run ≤ the 6GB budget,
flagging that TripoSR and rPPG never co-reside).

---

## Exit criteria

- [ ] `scripts\verify_phase4.py` → **PASS (13 passed, 0 failed)** in **real**
  mode with the network out (**DV-176**).
- [ ] Every manual box above ticked (**DV-177** and the per-task rows they
  cite — DV-166…DV-175).
- [ ] The committed VRAM table (§7) has its "Real peak VRAM" column filled in
  from the production machine.
- [ ] Interoperability of the exported `.glb`/`.obj` with an external 3D tool
  confirmed (**DV-170**).
- [ ] Real webcam capture (getUserMedia + MediaRecorder) round-trip confirmed
  in a real browser (**DV-172**), and a real browser-recorded webm clip
  decodes on the production machine (**DV-173**).
- [ ] Committed and tagged **`phase-4-complete`**
  (`dev_phases/PHASE_4_IMAGE3D_RPPG.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase4.py` (mock mode) prints
> `PHASE 4 OFFLINE VERIFY: PASS (13 passed, 0 failed / 13 checks)` and reports
> **peak VRAM 6.00GB / 6GB budget** — proving Image-to-3D's mesh/turntable/
> service-policy plumbing and rPPG's good-clip/bad-clip/disclaimer/zero-VRAM
> plumbing, end to end, offline. The real-engine / real-VRAM / real-browser /
> cable-out confirmations are **DV-166…DV-178** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
