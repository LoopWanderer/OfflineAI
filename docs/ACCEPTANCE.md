# Acceptance — the whole app, once, before sign-off (Task 9.1)

The acceptance run has two halves:

1. **`scripts/acceptance.py`** runs every check that can be judged without a person, one step at a time,
   and writes one report. On the 16 GB card it takes about **1 h 45 min** (1 h 44 min on machine 3, DV-436).
2. **This checklist** covers what only a person can judge: how pictures, sounds and texts come out, that the
   honest notices are on the pages, and that the browser talks only to this machine. It takes about
   **3 h 50 min**, so the two halves fit in one day.

The sign-off (Task 9.4) is: a fresh boot, the network cable out, the script, then this checklist, then
the report signed and committed. `docs/VERIFY_PHASE0.md` to `VERIFY_PHASE7.md` keep the detail behind
each item below; each item names its section there.

---

## 1. Before you start

- [ ] **The install is complete:** `env/bin/python scripts/verify_offline_install.py --require-models`
      passes.
- [ ] **The network is cut:** the cable is out and Wi-Fi is off. The script checks this itself (step A-01)
      and stops if a network route is still there.
- [ ] **Nothing else is running:** the app (`start_offline_ai.sh`) and anything else on the card are
      stopped. The script checks this too (A-02): it stops if port 8000, 8080, 8188 or 8100 is in use,
      if more than 1 GB of the card is taken, or if a process holds the card. Only one job may use the card
      at a time.
- [ ] **The desktop is off the card:** if the screen is driven by the same card, the desktop (Xorg or
      Wayland, the browser) holds 0.3 to 1.5 GB of it, and the largest jobs need nearly all 16 GB. Log out
      of the desktop and run the script from a text console (Ctrl+Alt+F3). If A-02 still finds more than
      1 GB in use, the login screen holds it: stop it for the run (`sudo systemctl stop display-manager`,
      and `start` afterwards). For a rehearsal with the desktop on, `--idle-card-gb 2` lets A-02 start;
      E-03 then gives the run's own share above what was in use at the start.
- [ ] **The input files are ready** (section 4), listed in a copy of
      `scripts/acceptance_inputs.example.json`.

## 2. Run the script

The sign-off run, on the owner's PC, with the network cut:

```bash
OFFLINE_AI_EXECUTION_MODE=real env/bin/python scripts/acceptance.py --inputs ~/acceptance_inputs.json
```

Other ways to run it:

| Command | What for |
|---|---|
| `env/bin/python scripts/acceptance.py` | mock mode: no models, about 2 minutes; shows the plumbing works |
| `... --allow-network` | a rehearsal where the network can't be cut, such as machine 3: a network route is reported as a SKIP, not a stop |
| `... --only tour,0,6` | some steps only: `tour` and the phases `0 1 2 3 5 6 7` |
| `... --port 8123` | another port for the servers the run starts (default 8100) |
| `... --idle-card-gb 2` | lets A-02 start with up to 2 GB of the card in use, such as a desktop on the same card (default 1) |

**What it runs**, in this order:

| Step | What it checks |
|---|---|
| A-01 | No network route (it reads the routing table; nothing is contacted) |
| A-02 | Nothing else holds the card or the app's ports |
| T-01 | **The tour** starts one real server, as `start_offline_ai.sh` does. The dashboard lists the six products, with no model loaded |
| T-02 to T-07 | Text Hub (a chat reply), Image Studio (a picture), Video Studio (a video look), Atelier (a brand concept), Knowledge Base (a document and a question about it), Audio Studio (speech). For each product: its page opens without loading a model; it does its task; afterwards only its own models are loaded; leaving it wipes its session files and unloads its models. Text Hub's chat model stays loaded for its idle window by design, until the next product loads its own |
| T-08 | Release VRAM: no model is left loaded, and the card is back at its starting level |
| T-09 | A server restart removes the Knowledge Base document and the session files made before it. Both are kept only while the server runs |
| P0 to P7 | `verify_phase0.py`, 1, 2, 3, 5, 6, 7, unchanged, one after another, each in its own process. Every PASS/FAIL/SKIP line of theirs goes into the report |
| E-01 | The owner's LoRA store is unchanged |
| E-02 | Files the run left in ComfyUI's input and output folders are deleted |
| E-03 | No job ran out of the card's memory. Each step reads what it added to its own log and to ComfyUI's and llama-server's logs. An out-of-memory line there fails the step when its own checks failed or it crashed. When they passed, ComfyUI or the app recovered (the tiled VAE retry, the Q4_K_M fallback), and the line is a **warning**, not a failure (the owner's answer CP). E-03 names the steps that warned and those that failed. It also gives the highest reading of the card (nvidia-smi, read every second through the whole run), the run's own share above the starting level, and a **warning**, not a failure, when the card came within 250 MiB of its total |

**The report** is `acceptance_runs/<date_time>/acceptance_report.md`. It has one line per step with its time
and peak VRAM, then every check of the verify scripts, and the detail of anything that failed. Card memory is
counted as in `docs/VRAM_MEASURED.md`: nvidia-smi's MiB ÷ 1,000, called GB (the 16 GB card holds 16,380 MiB,
16.38 GB). A warning leaves the step passed; the verdict line names it. Beside the report are:

- each script's whole output, `verify_phaseN.log`;
- the tour server's log, `tour_server.log`;
- what the scripts saved to look at, in `outputs/`: phase 1's replies, translations, essay and novel, and the
  pictures of phases 2, 3 and 7. Section 5 of this checklist uses them.

The script ends with exit code 0 when everything passed (SKIPs and warnings allowed), 1 when something
failed, and 2 when it refused to start.

**When a step fails**, open its log, fix the cause, and run that phase's script again on its own. Then run
the whole suite again from the top (Task 9.4, step 3).

**The run never touches the owner's data.** Every process it starts gets its own folders under
`acceptance_runs/<date_time>/data/`:

| Store | During the run |
|---|---|
| Knowledge Base (`backend/knowledge_base/store`) | the run's own, `data/kb_store` |
| Session files and picture results (`session_tmp/`) | the run's own, `data/session_tmp` |
| LoRA training runs (`training_runs/`) | the run's own, `data/training_runs` |
| Temporary files | the run's own, `data/tmp`, deleted at the end |
| The LoRA store (`backend/products/image_studio/loras`) | in mock mode the run's own, `data/loras`. With real ComfyUI it can't move, because ComfyUI reads only the real store; the run reads it without writing to it, and E-01 checks it is unchanged |
| ComfyUI's `input/` and `output/` | they can't move: ComfyUI writes there. E-02 deletes only the files that weren't there before the run |

Nothing in the run downloads anything or contacts the internet, in any mode. The servers it starts listen
on 127.0.0.1, and every request goes there.

## 3. Times on the 16 GB card

These are the times of the suite's run on machine 3's card (DV-436, 2026-12-18, `docs/BRINGUP_LOG.md`):

| Step | Time |
|---|---|
| The tour | 2 min 24 s |
| `verify_phase0.py` | 1 min 29 s |
| `verify_phase1.py` | 7 min 40 s |
| `verify_phase2.py` | 28 min 25 s |
| `verify_phase3.py` | 30 min 54 s |
| `verify_phase5.py` | 2 min 37 s |
| `verify_phase6.py` | 20 min 16 s |
| `verify_phase7.py` | 9 min 49 s |
| **In all** | **1 h 43 min 35 s** |

## 4. Input files

Without these, the scripts use drawn stand-ins. In real mode some checks need real files: speech for
transcription, a face for the face swaps, a person for the try-on. Copy
`scripts/acceptance_inputs.example.json`, point each path at a file on this machine (`~` works), and pass
the copy with `--inputs`. To let a script use its stand-ins, leave the script or the option out.

| Script | Option | The file |
|---|---|---|
| `verify_phase0` | `video`, `audio` | a clip and a recording with speech, for the Knowledge Base (P0-07) |
| `verify_phase2` | `face_source`, `face_target` | two photos of faces, for the face swap (P2-15) |
| `verify_phase2` | `lora_id` | the LoRA of the store to render through (P2-16); default: the first one listed |
| `verify_phase3` | `room`, `exterior`, `reference`, `furniture` | a room photo, a house front, a style reference and a piece of furniture |
| `verify_phase6` | `speech_clip` | a recording of someone saying "Hola, ¿cómo estás?" (P6-03) |
| `verify_phase6` | `person_photo` | a full-body photo of one person, head to feet (P6-10) |
| `verify_phase7` | `clip`, `face_source`, `staged_image` | a short mp4 with a face in it, a face photo, and a staged room |

Machine 3's runs used the files under `~/bringup_inputs` (the archives on the owner's PC).

---

## 5. The checklist by hand

Start the app with `./start_offline_ai.sh --open`. **Keep the browser's developer tools open on the
Network tab for the whole checklist.**

### 5.0 The whole app — 10 min

- [ ] The dashboard shows the six products, and the VRAM and RAM bars move. With the card busy, the VRAM bar
      reads like `nvidia-smi` (VERIFY_PHASE0 §3, §4).
- [ ] **On every page opened in this checklist, the Network tab lists only `127.0.0.1:8000`**: no other
      address, no font or script from elsewhere (VERIFY_PHASE0 §3).

### 5.1 Text Hub — 30 min

- [ ] Read phase 1's saved texts in `outputs/phase1/`: the replies answer the question, and the three
      translations you can judge say what the English says (VERIFY_PHASE1 §2, §4).
- [ ] Chat: state a fact, send two more messages, then ask for the fact back; it is remembered. Ask three
      personas a matching question each; each answers in character (§2).
- [ ] Attach a PDF that holds a fact the model can't know, and ask for it: the answer uses it. Drop in a
      photo and ask about it: the answer describes it (§2).
- [ ] Write an essay of about 1,500 words and a 2-chapter novel: they read as one piece each, and both
      download (§5).
- [ ] Turn on "Use Knowledge Base" and ask about a document in it: the answer uses the document and names
      it as its source (§6).

### 5.2 Image Studio — 35 min

- [ ] Look at every picture in `outputs/phase2/`. Each matches its prompt or edit: text to image, image to
      image, reference, inpaint (only the painted part changes), outpaint, background removal (clean
      edges), upscale (sharper, not only bigger), face restore, sketch, style transfer, try-on
      (VERIFY_PHASE2 §3–§5).
- [ ] Run **Enhance** on a dim photo: it comes out brighter, with natural colours (§4).
- [ ] Generate 4 pictures and click **Cancel**: it stops within seconds, and the VRAM bar falls (§9).

### 5.3 Virtual Staging — 35 min

- [ ] Look at every picture in `outputs/phase3/`. Furnish, restyle and exterior keep the room's or the
      house's lines (put the line map at 50 % over the result: the walls, windows and doors line up), and
      the placed furniture sits on the floor at a sensible size (VERIFY_PHASE3 §4, §5, §8).
- [ ] Make 3 extra angles: they look like the same room. **Both honest notices are on the page:** the
      angles are consistent stills, the clip pans and zooms over the photo, and neither is a 3D
      walkthrough (§6).
- [ ] Make a pan-and-zoom clip and a look-around tour, and play both (§6).
- [ ] Touch up a flaw with the brush, then upscale: the result replaces the current one, and Undo brings
      the earlier one back (§7).

### 5.4 Audio Studio — 30 min

- [ ] Speak one sentence in each of the 7 languages, and listen to the ones you can judge: clear, and in
      the right language (VERIFY_PHASE5 §3).
- [ ] **Record about 6 seconds with the browser's microphone** and clone the voice: the cloned speech
      sounds like the speaker (§3).
- [ ] Transcribe a real clip and download the `.srt`. Played in VLC, the subtitles match the speech and its
      timing (§5).
- [ ] Make an instrumental, a sung track with `[verse]`/`[chorus]` lyrics, and "Add my vocal" with a
      recording from the microphone: each sounds like music, and the vocal sits in the mix (§7).

### 5.5 Video Studio — 25 min

- [ ] Face swap on a real clip with sound: the face follows the head, and the sound is still there
      (VERIFY_PHASE7 §2).
- [ ] Upscale a clip 2×: the before/after shows real detail (§3).
- [ ] Run each of the six looks on one clip: each is clearly its look. **Anime's card says "Redrawn by AI:
      faces and details may change"** (§4).
- [ ] Look at the pictures in `outputs/phase7/` (§2–§6).

### 5.6 Atelier — 45 min

- [ ] Language Teacher: a Spanish A1 course. **The course page says it is written by AI and should be
      checked**, and the speaking practice shows the note *"Offline pronunciation scoring is approximate —
      feedback is word-level, not phoneme-level."* (VERIFY_PHASE6 §3).
- [ ] Wedding: an invitation with accented names (or Russian or Chinese): the letters come out right. A
      budget for 40 guests: its lines add up, and its questions make sense. Listen to the 60-second song
      (§5).
- [ ] Brand Designer: the marks have **no lettering**. The kit's zip opens, and the business card prints at
      3.5 × 2 inches (§7a).
- [ ] Clothes Designer: suggest from a real full-body photo, design a top and a bottom, and try them on. The
      person's face, hands and shoes stay their own (§7b).

### 5.7 Knowledge Base — 10 min

- [ ] Add a document, a photo, a video and a recording. Each **Open** shows the original. Cancel a video
      while it is being taken in: it reads "Stopped" and nothing of it stays. Delete one item, then
      **Clear** (VERIFY_PHASE0 §7, §8).

### 5.8 Leaving and stopping — 10 min

- [ ] Leave a product while its job runs (close the tab): the job stops, and its files are gone from
      `session_tmp/` (VERIFY_PHASE0 §9, VERIFY_PHASE5 §11).
- [ ] Stop the app with a product page still open, then start it again: the Knowledge Base is empty, and
      nothing of the last session is left (VERIFY_PHASE0 §11).

---

## 6. Sign-off

- [ ] The script's report says **Verdict: PASS**: on the owner's PC, in real mode, with the network cut
      (A-01 PASS, not SKIP).
- [ ] Every box of section 5 is ticked. Anything that isn't is written into the report, with its reason.
- [ ] The report is copied to `docs/acceptance_report.md`, dated and committed, and the commit is tagged
      `v1.0-offline-accepted` (Task 9.4).
