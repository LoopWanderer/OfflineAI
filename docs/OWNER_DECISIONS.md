# Owner decisions

What the owner has decided, what is still open for them, and their standing rules for the work. Every row says what was
asked, the options, the answer, and where it was built. The letters A to Z, then AA and on, are the questions' names in the
other documents.

## Open now

| # | Question | Context | Options and recommendation | Blocks |
|---|---|---|---|---|
| CZ | KI-352: German speech, after the fix still 1 clip in 45 with words nobody wrote (10 in 60 before; DV-439, machine 3, 2026-12-18) | The clip that went wrong had takes of 5.5, 5.4 and 2.9 s for a 1.2 s sentence: 2.4 times too long, under the 3× that gives two more takes, so it was kept. In 45 clips the two more takes were never given | **(a), recommended**: give the two more takes from 2× instead of 3× (`_FAR_TOO_LONG` in `tts.py`); mock tests, then 10 min on the card. (b): accept 1 in 45 as a known limit | DV-439 |
| EA | KI-354: Place My Furniture loses a long or tall piece (DV-141: the green sofa becomes a flat mat, the walnut bookcase a hollow frame) | The blend strength is picked by the box's share of the picture, but a long piece fills only a third of the default box, so it is redrawn at 0.65. Tried on the card at 0.45: each is the uploaded piece, a little pasted on (no shadow under it) | **(a), recommended**: pick the strength by the pasted piece's share, so these blend at 0.45; 15 min on the card. (b): shrink the redrawn area to the piece plus a margin for its shadow (not tried yet). (c): keep it and tell the user to draw the box to the piece's shape | DV-141 |
| EB | KI-353: Restyle's six presets that name only a look (modern, minimalist, industrial, mid-century, coastal, bohemian) barely change a furnished room; modern and minimalist give almost the same picture (DV-134) | The four presets given words that name pieces on 2026-12-12 (item 4 below) read clearly as their style | **(a), recommended**: words that name pieces for the six, written the same way as the four; about 20 min on the card. (b): accept as a known limit for 1.0 (low) | DV-134 |
| F | KI-116: ComfyUI reads the prompt anew when RAM is short | It costs about 100 s for each further try of a staged room on machine 3, which is capped at 31 GB. A machine with 64 GB may not have it | Nothing to choose yet. Keep ComfyUI's default cache and look at it on the owner's PC; if it happens there, `OFFLINE_AI_COMFY_EXTRA_ARGS="--cache-ram 1"` is the first thing to try (on machine 3 nothing was loaded twice with it, DV-411), or `--cache-classic` as long as there is RAM for it (item 8 below) | nothing |

## Decided on 2026-12-18: furnishing, budgets, five small fixes, machine 3, what comes next

The owner followed every recommendation, in the morning (AC to CJ) and in the evening (CK to CM), CN and CO after the acceptance run, CP to CR after the handover documents, CS to CW after the size report and the plan for the partly passed rows, and CX and CY after the first card batch of CV. The coordinator passed the
work to the bug-fix session the same day; the card checks follow when the code is on `main`.

| # | Question | The owner's answer | What follows |
|---|---|---|---|
| AC | Furnish a little more loosely? (DV-420: clearly broken furniture in 1 of 15 rooms instead of 4; small faults such as uneven legs in 6 instead of 2; the room stays the same) | **Yes:** `depth` 0.65 instead of 0.75 for Furnish only, in `IMAGE_STUDIO_STAGING_MODE_SAMPLER` | The slider still starts at 0.85 (lowering the default alone changes nothing, `fill_depth_strength` scales to it); Restyle and Exterior stay. Built 2026-12-18 (`bugfix-dec18`); **card check DV-430 passes**: what DV-420 found at 0.6, 1 of 12 rooms clearly broken. KI-262, KI-266 |
| BO | A button "Add a line" for wedding budgets? | **Yes:** an empty line at the end of the table, counted like any other | Built 2026-12-18 (`bugfix-dec18`); **passes on the card** (DV-432: the page and the button are right). KI-219 |
| CG | Furnish repaints a kitchen's fitted units and radiators (everything below 45 % of the picture is painted anew) | **(a)**, a "Keep this" brush on the Furnish page, reusing `frontend/js/mask_brush.js`: what the user paints stays the photo (taken out of the mask in `staging.write_band_mask`), plus a warning sentence. Not chosen: (b) the warning only, (c) leave it | Built 2026-12-18 (`bugfix-dec18`): the green brush, `keep` in the Furnish request, the sentence above it. **Card check DV-433 passes:** the brushed kitchen units and a radiator stay the photo, no seam at the edge. KI-270, KI-266 |
| CH | Five small fixes, all low | **Yes to all:** KI-271 (ask about the number of guests on every per-guest line, and when a line's price belongs to another thing); KI-272 (a white tile on the business card only if it adds contrast); KI-273 (save the business card at 300 dpi, and say when the tagline gets too small); KI-274 (accept Google's file names for Inter; the fonts README says fonts are read at start); KI-275 (one sentence on the Clothes Designer page that dress lengths are approximate) | Built 2026-12-18 (`bugfix-dec18`, mock mode). Card checks: DV-431 passes (the printer is left, DV-286); DV-432 partly, so lines counted in pieces ask too since the follow-up, and DV-434 passes. The tile needs a clear gain: 1.5 times the background's contrast (KI-272) |
| CI | Delete the scratch folders of the three closed sessions? | **Yes** | Done 2026-12-18: `/tmp/claude-1000/s/738155795421` (674 MB), `040065832786` (174 MB), `187188148981` (184 MB) |
| CJ | How to copy `~/bringup_inputs` (1.8 GB) to the owner's PC | **One archive to download** from the browser desktop (no SSH server runs on machine 3) | `~/Desktop/Downloads/bringup_inputs_2026-12-18.tar`, downloaded through the desktop's file panel; after the next card checks a second, smaller archive holds only what is new. Machine 3 stays until both are on the PC |
| CK | KI-400: a long tagline makes the horizontal logos twice as wide (3,050 px instead of 1,528 with 80 letters), so the name looks small | **(a)**: a long tagline goes on two lines in the horizontal logos. Not chosen: fewer letters on the page, a note, leave it | Built in mock mode (2026-12-18): a tagline wider than the name and than three times the logo's height goes on two lines; the name keeps its size; at 80 letters the logo is 1,777 px wide instead of 3,002. The brand sheet's line under the name too. A look at one kit on the card: DV-435. KI-400 |
| CL | What does the bug-fix session do next? | **(a)**: the acceptance suite (Task 9.1, `scripts/acceptance.py`, `docs/ACCEPTANCE.md`) first, then the handover documents `TROUBLESHOOTING.md` and `LICENSES.md` (part of 9.3) | The suite is built (2026-12-18): `scripts/acceptance.py` and `docs/ACCEPTANCE.md`. It passes in mock mode, in about a minute. Its run on machine 3's card is DV-436 (about 2 h 15 min). Its own data folders keep the owner's data untouched, and nothing in it goes online. `TROUBLESHOOTING.md` and `LICENSES.md` are written too (2026-12-18). `dev_phases/PHASE_9_FINAL_ACCEPTANCE.md` |
| CM | How long does machine 3 stay? | **(a)**: until the acceptance suite has run once on its card and both archives of `~/bringup_inputs` are on the owner's PC | The memory report and the second archive come first. The suite passed on the card (DV-436); a third part followed (`bringup_inputs_2026-12-18_part3.tar`, 47 MB), so machine 3 stays until all three parts are on the owner's PC |
| CN | How does the acceptance suite judge "the card had enough memory"? (KI-351: its 16 GB checks count GiB, so they can't fail on a 16 GB card) | **(c) with (b) as a warning**: a step fails when a job runs out of memory (an out-of-memory error in the logs); the report gives the highest reading in the documents' units (MiB ÷ 1,000) and warns, without failing, when it comes within a small margin of the card's own total | Rejected (a), a fixed line at 16.0 GB in the documents' units: DV-436 stayed only 67 MiB under it and ComfyUI fills the free memory, so it would fail by chance. Passed to the bug-fix session with KI-401. Built (2026-12-18, branch `bugfix-acceptance-memory`): E-03 "No job ran out of the card's memory"; a warning within 250 MiB of the card's total; the seven verify scripts' checks stay as they are (KI-351 says why); on the card: DV-437 |
| CO | When does machine 3 go? (CM said: once all three archive parts are on the owner's PC) | **(a)**: keep it until the fix of KI-351 and KI-401 has had a short run on its card (the product tour, not the whole suite), then let it go | Rejected (b), checking the fix on the owner's PC at the sign-off: a fault would show only then. About 1½ hours from the bug-fix session's restart. Done: DV-437 passed (2026-12-18, the tour and phase 6, 28 min, no warning); its run is in a fourth archive part, so machine 3 can go once the four parts are on the owner's PC |
| CP | The acceptance suite finds an out-of-memory line, but ComfyUI (tiled VAE retry) or the app (Q5_K_S → Q4_K_M fallback) recovered and the step's own checks passed: fail or warn? | **(b)**: a warning with the lines in the report; a failure only when the step's own checks fail (or the step crashed) | Rejected (a), failing as CN was first built: the result is right, so it isn't a failure the owner would see; the warning still says the PC is short of memory. Passed to the bug-fix session: `scripts/acceptance.py`, `docs/ACCEPTANCE.md`, `docs/TROUBLESHOOTING.md` row 70. Built (2026-12-18, branch `bugfix-oom-warning`) |
| CQ | Does the repository get a licence file? | **(a)**: no; it stays public without one, so others may read the code but not reuse it | A licence can still be added later; one given can't be taken back for copies made. `docs/LICENSES.md` §5 says so; nothing to do |
| CR | What does the bug-fix session do next? | **(a)**: after CP's follow-up, the rest of 9.3 (`export_product.py`, the product READMEs checked against the code), then the size audit 9.2 (a report; nothing deleted without the owner's OK), then the 77 partly passed rows | Passed to the bug-fix session the same day. The rest of 9.3 built 2026-12-18: `scripts/export_product.py`, and the product READMEs checked against the code (each now names the models it loads). The size audit built 2026-12-18 as a report (`docs/SIZE_REPORT.md`): nothing deleted; its §4 lists what could go, with sizes, for the owner |
| CS | What goes from `docs/SIZE_REPORT.md` §4? | **C and E only**: bge-m3's unused ONNX copy stops being downloaded (an ignore pattern in `scripts/download_all.py`, KI-300), and the Hugging Face login is deleted once the downloads are done | Kept: A (hard links), B (the Q4_K_M fallbacks: on a PC whose desktop uses the card they let large jobs finish, KI-401), D (`engines/llama_cpp/src`, for a rebuild offline), F, G. The lean core stays at about 63 GB, over the design's 40–55 GB, accepted. Passed to the bug-fix session |
| CT | The Hugging Face login on machine 3 | **(a)**: deleted before machine 3 goes; the owner revokes the token on huggingface.co (Settings → Access Tokens) | Done 2026-12-18 by the coordinator: `hf_home/token` and `hf_home/stored_tokens` deleted, without opening them; no other copy in the home folder. Revoking the token is the owner's |
| CU | 16 partly passed rows whose rest is a model limit or a small flaw, and DV-109 (a LoRA trained in FluxGym's own window) | **(a)**: accepted as known limits of 1.0, like CB; DV-109 is settled by its drop-in test | No condition for the sign-off. The rows: DV-048, 320, 277, 278, 383 (model slips); 142, 280, 373, 289, 368, 392, 397, 399, 409 (picture flaws); 363, 379 (KI-236); 109. DV-138 stays open with F. Done 2026-12-18: the 16 rows read "pass on Linux, with a known limit", DV-109 "pass", each naming what is accepted (`DEFERRED_VERIFICATION.md`) |
| CV | Where do the 13 partly passed rows that need a card run? | **(a)**: on machine 3, kept about one more day | The rest of the 77 rows: 28 settled on paper by the bug-fix session, 18 on the owner's PC (10 in one acceptance run with no network, 8 with the owner), DV-138 with F |
| CW | KI-271's rest: without a number of guests, table pieces written as one item "for each table" ask nothing, so a rerun of DV-432 can't pass without a code change | **(b)**: accepted as a known limit; DV-432 leaves the card batch (12 rows instead of 13) and joins CU's accepted rows | Rejected (a), matching "per table" words in English, German and Spanish: fragile. The dinner line already asks how many guests come, and entering the number recounts the budget. Done 2026-12-18: DV-432 reads "pass on Linux, with a known limit", and KI-271's status names CW |
| CX | German speech can still have words nobody wrote (KI-352: 2 of 15 clips in DV-362) | **(a)**: fix it, then check it on machine 3's card while it is there | Ideas from KI-352: KI-198's Russian remedy (the sentence without its full stop) tried on German, and more takes when every take is far too long. Passed to the bug-fix session; the card check to the hardware session. Built 2026-12-18 in mock mode (`bugfix-ki352`): German without its final full stop, and two more takes when every take is far too long; the card check DV-439 |
| CY | Sketch → Image with the Union ControlNet drops furniture from a sparse sketch at every strength tried (KI-107; DV-090: a sofa and lamp lost on the living-room sketch, the bedroom kept at 0.55; MistoLine, the default, is photographic on both) | **(a)**: accepted as a known limit; Union stays at 0.5 / 0.6 | DV-090 passes with a known limit; no condition for the sign-off |

## Decided on 2026-12-17: the way to release 1.0

| # | Question | The owner's answer | What follows |
|---|---|---|---|
| CA | Do the optional packs (SigLIP-2, ColQwen2.5, Higgs Audio v2) belong to 1.0? | No | They stay in the code, switched off. DV-031 to DV-035 and DV-185 are no condition for the sign-off. Their model files (21.7 GB) were deleted from machine 3 on 2026-12-17; `download_all.py --packs` brings them back |
| CB | Is 1.0 good enough although novels repeat events (KI-239) and courses can contain wrong facts (KI-220)? | Yes, both are accepted as known limits; the pages say so | DV-060, DV-064 and DV-065 are no condition for the sign-off. A better language model is a possibility after 1.0, not planned |
| CC | Is an encrypted, obfuscated bundle needed (Task 9.3)? | No, a plain copy | No 7-Zip archive, no PyArmor |
| CD | Windows or Linux? | **Linux.** No hardware tests on Windows | A pass on Linux is final. DV-001 and DV-324 are retired; DV-005, DV-027 to DV-030, DV-236 and DV-286 got a Linux version. Where older text says "the Windows machine", read "the final machine" |
| CE | Which Linux machine is the final one? | **The owner's own Ubuntu PC** | Install there by `INSTALL_LINUX.md` (Task 8.1), with a network for the downloads, then pull the cable for Task 8.5. DV-028 and DV-029 (an install that never has a network) are not needed. Machine 3 stays the test machine until then; copy its `~/bringup_inputs/` before it goes |
| CF | Delete the Windows files? | Yes: the three `.bat` files and `INSTALL_OFFLINE.md` | Done 2026-12-17, with every line that pointed to them. What was worth keeping is in `INSTALL_LINUX.md` §1. The few Windows branches in the Python code stay |
| – | The e-mail address in commits (the repository is public) | Hide it from now on | `user.email` of this repository is GitHub's no-reply address; set it on every new machine. Old commits keep the old address |
| – | Clean up machine 3 | Yes, by the list of 2026-12-17 | Done 2026-12-17: 49.8 GB freed (`BRINGUP_LOG.md`) |

## How to work (the owner's standing rules)

- One GPU job at a time; only one ComfyUI can run (port 8188). Before each job check that the card is idle
  (`nvidia-smi` about 2 MiB) and that ports 8000, 8188 and 8080 are free. Stop only processes you started.
- Staging needs `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`. Give the smoke scripts a
  generous `--timeout`. Record wall time, peak VRAM (`nvidia-smi` every 2 s; 0.2 s for short peaks) and peak
  RAM (the cgroup's `total_rss`) for each job. `scripts/bringup/measure.sh <label> <command...>` does this
  (machine 2's harness in `~/bringup_inputs/stage2/tools/` was lost with the machine); starting ComfyUI by hand:
  `INSTALL_LINUX.md` §4a.
- Look at every output image: a job that completes can still be wrong.
- Seeds 20261210 and 4242; 1024×768 for staging.
- Pictures of people: synthetic only, made with the app's FLUX Generate, kept in `~/bringup_inputs`, never
  in the repo. Sheets go beside the results in `~/bringup_inputs/`. *Exception (the owner, 2026-12-15):* the
  video targets (the clips a face is swapped onto, or upscaled) may be openly licensed real footage, kept
  outside the repo in `~/bringup_inputs/video/` with its credits (`scripts/bringup/fetch_video_inputs.sh`:
  two CC BY-SA 4.0 Wikimedia Commons clips). The source face of a swap stays synthetic
  (`scripts/bringup/make_inputs.sh`, `faceswap_source`).
- A default, recipe or strength changes only after the owner has seen the sheet and chosen. Pure bug fixes
  (crashes, wrong wiring): fix them, add a regression test, record a KI row (take the highest number in
  `KNOWN_ISSUES.md` plus one; with two sessions at work, agree on a range for each first).
- Ask the owner before installing system or Python packages, before deleting model files, and before a step that
  would take more than about 40 GB of disk.
- Record: flip ledger rows in `DEFERRED_VERIFICATION.md` naming the machine, update the KI rows, add a dated
  `BRINGUP_LOG.md` entry per piece of work, correct `PROJECT_STATUS.md` §2, §3, §6 and its date in place (no history
  there), and keep the tables of this page current.
- Before committing code, run the affected tests or the full suite
  (`CUDA_VISIBLE_DEVICES="" OFFLINE_AI_COMFY_PORT=18188 env/bin/python -m pytest -q`, 8 to 15 min).
  Scan the diff for tokens, emails and hostnames: the repo is public. Commit each step on `main` with its docs, then push.

## The first nine decisions (2026-12-11, machine 2)

The owner approved every recommendation on 2026-12-11 and said on 2026-12-12 to start. All are done or dropped but item 8,
which waits for Windows. The sheets, inputs and harness named below were outside the repo on machine 2 and were lost with it
on 2026-12-15; the decisions stand. Gates: **Do**: approved as described. **Sheet → owner**: show a side-by-side sheet and wait for
the choice. **Ask first**: needs a separate OK.

| # | Issue | Decision | Gate | Status |
|---|---|---|---|---|
| 1 | KI-125: Place loses the piece in a small box | Denoise 0.45 for small boxes only; the size threshold comes from one more sheet | Sheet → owner (threshold) | done 2026-12-12: the owner chose 0.45 below 10 % of the picture; built, tested and confirmed through the app (KI-125 fixed) |
| 2 | KI-123: child face ignores the age | Sheet of a later PuLID `start_at` plus stronger age words | Sheet → owner | dropped: child-face removed 2026-12-12 at the owner's request |
| 3 | KI-129: Storyforge photoreal looks like CGI | Sheet of the cinematic film LoRA with photographic wording | Sheet → owner | dropped: Storyforge Studio removed 2026-12-12 at the owner's request, so the film-LoRA question is moot (the sheets `KI-129_photoreal_film*.png` stay on machine 2) |
| 4 | DV-134: four style presets look alike | Sheet of the weak presets with palette "No preference"; stronger preset words if still weak | Sheet → owner | done 2026-12-12: the owner chose palette "No preference" as the default and the stronger words (farmhouse without its floor lamp); built, tested and confirmed through the app |
| 5 | KI-121: Edit follows the photo over a short prompt | A hint in the Edit pane (**Do**); a sheet of a softer subject mask for replace-background | Do + Sheet → owner | done 2026-12-12: the hint, and the owner chose grow 32 / feather 16 for replace-background; built, tested and confirmed through the app (KI-121 fixed) |
| 6 | KI-127: the sweep reloads the wrong base | Reload whichever base was loaded before the sweep | Do | done 2026-12-12 (code and tests; KI-127 fixed) |
| 7 | KI-109 (exterior): curb appeal does nothing | Sheet of Fill bands for lawn and sky; a segmentation model only with a separate OK | Sheet → owner; model: Ask first | done 2026-12-12: the bands didn't green the lawn or brighten the sky (`KI-109_exterior_bands.png`); the owner kept `exterior.json` and hid the lawn and sky choices; no segmentation model |
| 8 | KI-116: ComfyUI re-encodes under RAM pressure on Linux | Keep ComfyUI's default cache; check on the Windows machine | Do (record only) | approved, waits for the final machine (F) |
| 9 | KI-120 / KI-119 leftovers | Delete the two "Hero" stub LoRAs and facexlib's three unused weight copies | Do | done 2026-12-12 (deleted; face swap and face restore ran with no download line) |

## The questions since 2026-12-13, with their answers

Everything here is answered and built, except F (above); AC's second half was answered on 2026-12-18 and is being built. The answers of 2026-12-15 are under the table.
W and X are about the look-around tour, with DV-373's pictures. **W, yes:** the view stops at 52° up and down instead of 60°. At 60°
the tip of the twisted middle showed in three of four rooms, at 52° in none (`run_g9_tour/v_2.jpg`, `v_pano.jpg`). **X, yes:** the
app names the colours of the walls, the floor and the ceiling for the AI itself (KI-229); the photo reader finds them, and a
description typed by the user comes first. With the colours named the invented walls keep the photo's warmth. Both were built the
same day; DV-392 is the check with the real models.

| # | What | Why it waits | Where |
|---|---|---|---|
| A | ~~KI-011's message size cap~~ **Done 2026-12-15** (the owner's answer): no extra chat-size cap. llama-server's 16,384-token context check stays the limit, and an over-long message gets the plain "too long" message in the bubble (DV-298). KI-011 fixed | — | `KNOWN_ISSUES.md` KI-011; DV-298 |
| B | **The smaller choices made in the 2026-12-12 core fixes** (B1–B10 under the table). **Answered 2026-12-15:** B1–B5, B7, B9 and B10 kept as built; B6 (Release VRAM asks first while a job runs) and B8 (a plain busy message) built 2026-12-15 on branch `owner-decisions-2026-12-15` | — | `BRINGUP_LOG.md` 2026-12-12 "the core fixes", "the doc audit's quick fixes" |
| C | ~~Delete machine 2's three mock LoRAs~~ **Done 2026-12-13** (the owner's OK): `marco-77e97a`, `marco-8c1cc4` and `marco-515a44` (`.safetensors` + `.json`, `trainer_mode: mock`) deleted from `backend/products/image_studio/loras/`, and their run folders `training_runs/img-77e97a2b5fc3`, `img-8c1cc4964ed6`, `img-515a442bf9e2` with them. The store now holds only `interior_style`; `training_runs/` is empty | — | KI-146 |
| E | **Installs for the next stages**: approved 2026-12-15. **ACE-Step, XTTS-v2 and FluxGym installed on machine 3 on 2026-12-15** and checked on the card (`INSTALL_LINUX.md` §5a–§5c; `BRINGUP_LOG.md` 2026-12-15 "the approved installs"). **KI-049 option (c): tried with the owner's OK for the extra packages, then closed as won't fix** (2026-12-15; under the table, "KI-049: what option (c) needs"): detectron2 can't be built with machine 3's compiler | — | `PROJECT_STATUS.md` §4a, §6 items 4–5; KI-098, KI-049 |
| F | Item 8 above (KI-116) | Waits for the final machine | — |
| G | **KI-157: wait for ComfyUI to free the card before the next load** (added 2026-12-15). Leaving a page or switching an Atelier card mid-FLUX-job marks the card free at once, but ComfyUI frees it only when the interrupted step ends (up to ~10 s); a llama-server, whisper, XTTS or ACE-Step load in that window can run out of memory (seen on machine 3: a Wedding plan sent at once after leaving Brand Designer) | The fix (the next load outside ComfyUI waits until ComfyUI is idle and its VRAM has dropped) needs a new time limit, and limits are the owner's call. **Done 2026-12-15** (built on branch `owner-decisions-2026-12-15`, mock mode): the load waits up to 30 s (`OFFLINE_AI_COMFY_FREE_WAIT_S`); KI-157 fixed; on the card: DV-299 | `KNOWN_ISSUES.md` KI-157; DV-294, DV-299 |
| H | **KI-153: ReActor on the GPU** (added 2026-12-15). Video face swap runs on the CPU (24.6 min for 165 frames on machine 3) because onnxruntime's CUDA provider can't find `libcurand.so.10` | It needs a package (the CUDA 13 curand wheel in ComfyUI's venv), then a library-path change and a timed run. **Done 2026-12-15** (approved the same day): installed on machine 3, the 165-frame swap in 111 s on the GPU (24.6 min on the CPU), peak 3.85 GB; KI-153 fixed | `KNOWN_ISSUES.md` KI-153 |
| I | **KI-154: how a video face swap shows its five passes** (added 2026-12-15). The bar fills five times and the ETA counts from the first pass | Restarting the ETA per pass is a plain fix; whether the bar shows one pass at a time, named, or the whole job is a display choice. **Done 2026-12-15** (mock mode): one named bar per pass, the ETA restarting with each; built on branch `owner-decisions-2026-12-15`, card check DV-300 | `KNOWN_ISSUES.md` KI-154; DV-300 |
| J | **KI-160: what the app does when ComfyUI stops running prompts** (added 2026-12-15). A ComfyUI whose prompt worker has died (KI-159, fixed) or whose queue is stuck still answers on its port, so each job waits the full 30-minute limit at 0 % and then fails as a timeout, and every later job does the same until ComfyUI is restarted by hand | The fix (fail the job, or restart ComfyUI, once a prompt has sat queued with nothing running for some time) needs a new time limit and a choice between failing and restarting. **Answered and built 2026-12-15:** a prompt waiting with nothing running and no progress for `COMFY_STALL_S` = 120 s (`OFFLINE_AI_COMFY_STALL_S`, 0 = off) fails its job with a plain message; the app restarts its own ComfyUI, never an outside one; no retry. KI-160 fixed; on the card: DV-301 | `KNOWN_ISSUES.md` KI-160; DV-301 |
| K | **KI-163: keep people out of the staging sweep** (added 2026-12-15). A Wan sweep of an empty room had a passer-by walk into its last second | A prompt change is a recipe change: it waits for a sheet of sweeps with and without "people, person, walking" in the negative prompt. **Answered and built 2026-12-15:** the sheet (3 seeds × without/with) was made on machine 3 and the words adopted; people in 3 sweeps of 3 without them, 1 of 3 with; KI-163 partly fixed, the rest is M | `KNOWN_ISSUES.md` KI-163; DV-302 |
| L | **KI-165: the audio engines' VRAM estimates** (added 2026-12-15, from the installs). ACE-Step (`music`) is estimated at 3.5 GB but holds ~8.1 GB on the card (peak 8.34 GB for a 30 s song, 10.36 GB for a second as a 60 s song is decoded); XTTS-v2 (`tts`) is estimated at 5.0 GB and peaks at 2.2 GB. Only the VRAM meter and the job details read these numbers, so the meter under-reports a song by ~4.6 GB | Either raise the estimates (`music` ~8.5 GB, `tts` ~2.5 GB), or turn on ACE-Step's CPU offload to keep it near 4 GB (slower, not measured): a default and a speed trade-off. **Answered and built 2026-12-15:** option (a), `music` 8.5 GB and `tts` 2.5 GB, CPU offload stays off; KI-165 fixed (Phase 5's verify budget is now the 16 GB card) | `KNOWN_ISSUES.md` KI-165; DV-205 |
| M | **KI-163's rest and KI-170: the sweep prompt for an empty room** (added 2026-12-15, from K's sheet). With "people, person, human figure, walking" in the negative prompt, one sweep of the empty room in three still had a woman standing at the left edge (seed 20261210); and the empty room's sweep barely moves at all (the frame shifts under 10 px in 3.9 s, the zoom within 1 %), with or without the words, while the furnished room's is a clear push-in | Each fix is a further change to the sweep's positive prompt (e.g. "an empty, unoccupied room"; a stronger push-in), or accepting the clip as it is: a recipe choice that would need another sheet. **Answered and built 2026-12-15:** no generative model for the clip; it is now a pan and zoom over the staged photo, made in code, and Wan2.2 is out of the app. KI-163 and KI-170 retired | `KNOWN_ISSUES.md` KI-163, KI-170; DV-302 (retired), DV-303 |
| N | **Video Studio's Style without Wan** (added 2026-12-15, with M). Style ran on Wan2.2's video-to-video: minutes a clip, the whole card, and faces that changed | Which looks to keep and how to make them. **Answered and built 2026-12-15:** six looks made with classic image filters on the CPU, and a time-boxed test of FLUX keyframes for the three looks filters can't make (Claymation, 3D animation, Anime): Anime passed and is in Style, labelled "Redrawn by AI: faces and details may change" (DV-305); Claymation and 3D animation failed and were dropped | `backend/products/video_studio/README.md`; DV-304, DV-305 |
| O | **Should Release VRAM stop every running job?** (added 2026-12-15, from KI-175). The page asks "A job is running. Stop it and free the GPU?" (B6), but OK only freed the card: most jobs went on, and one that needed ComfyUI again (e.g. Multi-view's next angle) loaded its model again, unseen by the meter | It changes what the button does on every page. **Answered and built 2026-12-15:** yes, it cancels every running job, the way leaving its page does | `backend/main.py` `release_vram`, `backend/job_context.py` `cancel_all`; KI-175 |
| P | **Cancel buttons for essays, novels and ComfyUI pictures** (added 2026-12-16, from KI-014 and KI-043). A job that is running can only be stopped by leaving its page or with Release VRAM, which stops every job and unloads the models. Since 2026-12-16 a second essay or novel is refused while one runs, so a long novel started by mistake blocks the next one until then | It adds a control to several pages. The server side is small: a job can already be cancelled, and a cancelled ComfyUI prompt is now taken off the queue. Options: (a) a Cancel button beside the progress bar of every job, (b) only for essays and novels, (c) leave it. Recommended: (a). **Answered and built 2026-12-16:** yes, every job, on every page. The button stops that job alone: other jobs, finished results, uploads and the loaded models stay. A LoRA training asks first. A song can't be broken off halfway, and the page says so. While a model is still loading there is no job yet, so no button | `frontend/js/job_cancel.js`, `backend/job_context.py` `cancel_job`; `KNOWN_ISSUES.md` KI-014, KI-043; DV-318 |
| Q | **A Japanese reading dictionary for speaking practice** (added 2026-12-16, from KI-067). If the lesson says 今日 and the app hears きょう, the word counts as wrong, although it was said right. Chinese and kana are fixed | It needs a package. Options: (a) `pykakasi`, Python only, with its dictionary inside (licence GPL-3.0); (b) `fugashi` with `unidic-lite`, more exact, larger, a compiled package; (c) leave it. Not tried yet. Check size and licence before choosing. **Answered 2026-12-16:** not now. A Japanese word in kanji against the same word in kana stays a miss | `KNOWN_ISSUES.md` KI-067 |
| R | **A font for invitations with accented letters** (added 2026-12-16, KI-203). Every letter outside plain English prints as an empty box on the card: "José & Zoë" loses its é and ë, and Cyrillic, Chinese, Japanese and Korean don't print at all. The two fonts the app names for invitations (Great Vibes, EB Garamond) were never added, so every card uses a plain built-in font | It changes how every card looks, or needs a download. Options: (a) add the two named fonts, and Noto Serif CJK for Chinese, Japanese and Korean (all three under the open SIL licence); (b) no download: use the system's fonts, as Brand Designer does; on machine 3 that is DejaVu, with WenQuanYi for Chinese; (c) leave it. Recommended: (a), with (b) as the fallback when a font is missing. **Answered and built 2026-12-16:** (a), with (b) as the fallback. The two small fonts (1.1 MB together) are in the repository; Noto Serif CJK (26 MB) is in the download script | `wedding/fonts/README.md`; `KNOWN_ISSUES.md` KI-203; DV-236, DV-319 |
| S | ~~KI-188: how close must a Knowledge Base document be before chat and essays use it?~~ **Answered and built 2026-12-16:** 0.45 instead of 0.30 (`TEXT_HUB_KB_MIN_SCORE`). **Asked after it, same day: the wedding planner too?** Yes, 0.45 (`WEDDING_KB_MIN_SCORE`, its own setting) | It was a default. Measured on machine 3: unrelated questions score up to 0.435, relevant ones from 0.464; with 0.45 ten of ten test questions came out right. The risk is that a loosely worded question finds nothing and is answered without the Knowledge Base; the sample is small (23 questions, all in English), and the planner wasn't measured | `KNOWN_ISSUES.md` KI-188; DV-327, DV-328 |
| T | ~~Japanese speech needs a package (KI-197)~~ **Answered and done 2026-12-16:** (a), install it. On machine 3: cutlet 0.5.2, fugashi 1.5.2, jaconv 0.5.0, mojimoji 0.0.13 and unidic-lite 1.0.8, 252 MB; nothing else in `env/` changed | It was an install. Licences: MIT, BSD-3-Clause and Apache-2.0; the dictionary inside (UniDic 2.1.2) BSD, or GPL or LGPL at choice. Where they are missing, the page says that Japanese isn't installed. Question Q (a reading dictionary for speaking practice) stays "not now", although the same dictionary is now there | `KNOWN_ISSUES.md` KI-197; `INSTALL_LINUX.md` §5a, `INSTALL_OFFLINE.md` §1.2; DV-360 |
| U | **Flashcards and garment pictures on light grey instead of white** (added 2026-12-16, KI-223). On white many come out soft, as if out of focus (11 to 49 px edges). Logo marks had the same fault and have been sharp (2 to 3 px) since they are drawn on light grey, your choice of 2026-12-10 | It changes two recipes. Options: (a) light grey for both, checked with the same seeds before and after; the cards then show a light grey square on the page; (b) only the garments, which are the input of the try-on; (c) leave both. Recommended: (a). **Answered and built 2026-12-16:** (a), light grey for both, and for the garments designed on Image Studio's Try-On page, which use the same wording | `KNOWN_ISSUES.md` KI-223, KI-102; DV-213, DV-288, DV-368 |
| V | **Which language a Language Teacher course explains itself in** (added and answered 2026-12-16, from KI-220). The courses explained themselves in the language being learned, and the English one in Russian | **Answered and built 2026-12-16:** every course explains itself in English: titles, description, grammar notes, translations and what to do in an exercise. The English course uses simple English, with no other language in it; where other courses have a translation, it has a short explanation | `KNOWN_ISSUES.md` KI-220; DV-365 |
| Y | **Try-On: the garment keeps its shape, with white around it** (added and answered 2026-12-16, KI-208). The recipe squeezed the garment's picture to the shape of the person's photo | It changes what the try-on model gets. **Answered and built 2026-12-16** (through the project-status session): yes, as the model's makers do it, in Image Studio's Try-On and in the Clothes Designer. If the edge between a light grey garment picture (U) and the white shows in a result, that is a new question | `KNOWN_ISSUES.md` KI-208; DV-376 |
| Z1 | ~~Transcription: skip silent stretches, and don't carry earlier text along~~ **Answered and built 2026-12-16** (from KI-183): yes, both are the new default | It changed a default: music and silence came back as invented sentences. Each has its own switch: `OFFLINE_AI_KB_WHISPER_SKIP_SILENCE` and `OFFLINE_AI_KB_WHISPER_CARRY_TEXT` | `KNOWN_ISSUES.md` KI-183; DV-315 |
| AA | **Transcription: the example sentence that brings punctuation back** (added 2026-12-16, from KI-183's second fix, KI-236). Whisper gets a short, well-punctuated sentence before each recording. Measured on ten minutes of reading and 36 short pieces in seven languages: punctuation, capitals and short subtitles are back, and invented endings fall from 14 to 6 of 36. But a piece of the sentence itself can appear at the end of a recording that stops in mid-sentence, and Chinese gets worse: repeats and invented credits | It is a default. Options: (a) keep it for six languages and leave it out for Chinese; (b) leave it out for all: no slips, but no punctuation in long recordings; (c) as it is. Recommended: (a), and a last part that is only a piece of the sentence is dropped, which changes no default. **Answered and built 2026-12-16** (through the project-status session): (a), with that. A suspected ending is first listened to again, so nothing that was really said goes | `KNOWN_ISSUES.md` KI-236; DV-363 |
| BA | **The wedding budget: fields for price and number, and the dollar sign** (added 2026-12-16, from KI-241). The table now shows "58 × 40 guests =" beside the amount, as text. If 44 guests come instead, you change the amount yourself. The totals always have a dollar sign, also when the offers are in euros (KI-211). **Answered and built 2026-12-16: yes to both, (1) and (2)(a).** Price and number are fields, and the app works out the amount and the totals while you type. An amount you typed yourself stays, with the worked-out one in small print below it, until you empty the field. There is no currency sign | It adds fields to the page, or changes what it shows. Options: (1) make price and number fields that can be changed, and the app works out the amount: yes or no; (2) the sign: (a) none; (b) the one of the offers, chosen by the AI; (c) as it is. Recommended: (1) yes, (2) (a) | `KNOWN_ISSUES.md` KI-211, KI-241; DV-381, `tests/test_wedding_page.py` |
| AB | **A replaced background: crisp scenes instead of pale ones** (added 2026-12-16, from KI-232 and DV-374). "Replace the background" draws pale, soft scenes, and beside the person a strip of the AI's own version can show, such as a second jeans edge between the legs. The cause is clear: the noise mask makes the scene dull, the soft edge of 32 and 16 px leaves room for a second person. Tried on the card with the same seeds, on five photos: without the mask and with a soft edge of 8 px the trees, the snow and the vines are crisp, the colours stronger, the scene much the same as before, and the second jeans and the second coat hem are gone. Without any soft edge the person is just as clean, but the scenes are less good **Answered and built 2026-12-16: (a).** No noise mask and a soft edge of 8 px, in Image Studio and Wedding. At 8 px a thin, wavy strip of the AI's version can still show along a dark sleeve, so the same five photos are to be drawn with about 4 px too (DV-390) | It changes a recipe, for Image Studio and Wedding. Options: (a) leave the noise mask out and make the edge 8 px; (b) as it is. Recommended: (a) | `KNOWN_ISSUES.md` KI-232; sheet `run_g9_direct/sheet_ab.png`, DV-390 |
| BB | **Novels: say on the page that a book is a draft** (added and answered 2026-12-17, from KI-237 and KI-239). A novel still tells its main events more than once, and the plan of a very long one repeats itself | It adds a sentence to the page. **Answered and built 2026-12-17** (through the project-status session): yes. Beside the form: "What you get is a draft, not a finished book: events can repeat, above all in a long one." Above the book: "This is a draft written by AI. Events can repeat, so read it through before you use it." Always visible; the downloaded file stays as it is | `KNOWN_ISSUES.md` KI-237, KI-239; DV-393 |
| BC | **The wedding budget: the number of menus, and double offers** (added and answered 2026-12-17, from KI-241). With six vegetarians and three children the plan had 49 menus for 40 guests, and often both bridal bouquets | It changes numbers the AI wrote, and adds a button to the page. **Answered and built 2026-12-17** (through the project-status session): yes to both. The app takes the special menus off the main one when the plan is made, and the line says so. A special menu for everybody that nobody asked for isn't counted. Two lines for the same thing are marked, and the couple keeps one with a click; the other stays in the table, out of the total. The app never chooses, and never changes what somebody typed or saved (BA) | `KNOWN_ISSUES.md` KI-241; DV-398, `tests/test_wedding_choices.py` |
| BD | **Extra angles: paint the sides first** (added and answered 2026-12-17, from KI-258). Two of the three default angles of a furnished room had a dark strip at the side the move uncovers | It makes a set of angles one to two minutes longer. **Answered and built 2026-12-17** (through the project-status session): yes. FLUX Fill paints the picture wider once, and all angles are cut from it. If that fails, the angles are made as before and the page says so | `KNOWN_ISSUES.md` KI-258; DV-399 |
| BE | **Clothes Designer: shoes stay, and long coats are long** (added and answered 2026-12-17, from KI-257 and KI-214). Trying on trousers drew the shoes anew, and a knee-length coat could only come out as a jacket | It changes where the app paints. **Answered and built 2026-12-17** (through the project-status session): yes to both. The area for trousers, skirts and shorts ends where the shoes begin. The one for a coat follows the chosen length and covers the gap between the legs. The note on the page names shoes too. Found on the way and left as they are, for the owner to decide: dresses redraw the shoes too, and "tunic length" tops end at the hips | `KNOWN_ISSUES.md` KI-257, KI-214; DV-403, DV-404 |
| BF | **The wedding budget: hours that don't fit the note** (added and answered 2026-12-17, from KI-213). Four waiters were counted with one hour each, and the note on the same line said four | It adds a sentence to the page. **Answered and built 2026-12-17** (through the project-status session): yes for such a line: the page asks which is right, and no number changes. No to a sentence on every line whose hours are only an assumption | `KNOWN_ISSUES.md` KI-213; DV-405 |
| BG | **The wedding budget: names that say what a line is** (added and answered 2026-12-17, from KI-260). Five lines were called by the caterer's name, so the app couldn't tell the menus apart | It changes names the AI wrote. **Answered and built 2026-12-17** (through the project-status session): yes, when the plan is made: the offer's own words for the price, or what the note says; the supplier goes into the note. Typed names and saved plans stay | `KNOWN_ISSUES.md` KI-260; DV-406 |
| BH | **The wedding budget: one piece for each table** (added and answered 2026-12-17, from KI-261). Table flowers were counted once per guest, 40 for five tables | It changes numbers the AI wrote, and adds a sentence to the page. **Answered and built 2026-12-17** (through the project-status session): yes. The line says that the app counts one for each table, and the number can be changed. Place cards, napkins, menu cards and favours stay one per guest | `KNOWN_ISSUES.md` KI-261; DV-407 |
| BI | **Logos with a glow: a light tile on dark colours** (added and answered 2026-12-17, from KI-253). A glow or a soft shadow has no edge to cut along, so it left a frayed light disc on dark colours | It changes how such a logo looks in the kit. **Answered and built 2026-12-17** (through the project-status session): yes. Such a mark stands on a light tile with a clean edge on dark colours. Clean marks and light backgrounds stay as they are. The picture decides, not the words of the idea | `KNOWN_ISSUES.md` KI-253; DV-409 |
| BJ | **Novels: language, headings, and a last try with the plan** (added and answered 2026-12-17, from KI-259 and KI-237). German and Spanish scenes were drafted in English first, and chapters of a long plan still repeat each other | It makes the plan of a long book slower. **Answered and built 2026-12-17** (through the project-status session): yes to both. A book's language is named from the first request on, and the headings are in it. Doubled chapters are planned anew one at a time. If the card shows that it doesn't help, it comes out again and the sentence on the page (BB) stays; no more tries after that | `KNOWN_ISSUES.md` KI-259, KI-237; DV-408, DV-410 |
| AC | **Furnish: solid furniture, or a room that stays exactly as it is** (added 2026-12-17, from KI-262 and KI-266). In 4 of 12 furnished rooms a chair, a stool or part of a sofa is see-through or missing, depending on the seed. With the slider "Structure fidelity" at its lowest, the same photos and seeds give solid furniture in 8 of 8, and more of it. The price: in the living room the line between wall and floor, which already moves up with the default, moves a little further (with three seeds 482, 530 and 555 px at the default, 482, 513 and about 535 at the lowest; 567 is right). In the kitchen and the dining room it stays. A value in between hasn't been tried | It is a default. Options: (a) a sentence at the slider: "Furniture looks like glass? Move this down, or stage the room again", and the default stays; (b) a lower default, after a test on the card with values in between, on three rooms and three seeds (about an hour); (c) as it is. Recommended: (a) now, and (b) as the next check. **Answered 2026-12-17: (a), and built; (b) is being tested,** and the default stays until the owner has seen it. **(b) answered 2026-12-18:** yes, `depth` 0.65 for Furnish only, after DV-420 (see "Decided on 2026-12-18" above) | `KNOWN_ISSUES.md` KI-262, KI-266; `~/bringup_inputs/dv_checks/run_g13_chairs/sheet.png`, `sheet_floor_line.png` |
| AD | **Novels: does the second look at the plan stay?** (added 2026-12-17, from KI-237 and DV-410; it follows from BJ). BJ says it comes out again if the card shows that it doesn't help. The card says both: in plans of 25 chapters it halves the doubled chapters (23 before, 11 after in six plans) for at most 23 seconds. In a plan of 60 it does nothing (43 before, 40 after) and costs a minute and a half. Once it also planned the last chapter anew, so the planned ending was gone | It changes how a long book is planned. Options: (a) it stays for books of up to 30 chapters, never touches the last chapter, and is left out for longer ones; (b) it comes out altogether. Recommended: (a). Either way the sentence on the page (BB) stays, and nothing more is tried. **Answered and built 2026-12-17: (a)** | `KNOWN_ISSUES.md` KI-237, KI-268; DV-410, DV-415 |
| BK | **Extra angles: keep the wider picture** (added and answered 2026-12-17, from KI-263). A set of three angles takes 9 to 14 minutes since the room is painted wider first | It shows an older picture's sides again. **Answered and built 2026-12-17** (through the project-status session): yes. The widening stays on. The next angles of the same still and seed start from the wider picture that is there, so FLUX Fill isn't loaded again | `KNOWN_ISSUES.md` KI-263; DV-411 |
| BL | **Clothes Designer: shoes under dresses, and tunics** (added and answered 2026-12-17, the rest of BE). A dress drew the shoes anew, and a "tunic length" top ended at the hips | It changes the area that is painted. **Answered and built 2026-12-17** (through the project-status session): yes to both. "Maxi" dresses and everything else stay as they are | `KNOWN_ISSUES.md` KI-257, KI-214; DV-412 |
| BM | **Brand kit: the light tile on light colours too, and a name one can read** (added and answered 2026-12-17, from KI-253 and KI-215). On light colours a glow was a grey, frayed disc, and on a dark product photo the name couldn't be read | It changes how such kits look. **Answered and built 2026-12-17** (through the project-status session): yes to both. A mark that gets the tile on dark colours gets it everywhere but in the transparent files; kits of marks without one stay as they are. The photo under the name decides between dark and light letters | `KNOWN_ISSUES.md` KI-253, KI-215; DV-413 |
| BN | **The wedding budget: what is left out, and things there is only one of** (added and answered 2026-12-17, from KI-265 and KI-267). Three of eight budgets forgot the waiters without a word, and one counted the bridal bouquet once for each guest | It adds a sentence to the page, and changes a number the AI wrote. **Answered and built 2026-12-17** (through the project-status session): yes to both. The page names what the offers price and the budget has no line for; it adds nothing and changes no number. One bouquet, one arch, one cake stand are counted once, and the line says so | `KNOWN_ISSUES.md` KI-265, KI-267; DV-414 |

### The owner's answers (2026-12-15)

- **A (KI-011):** no extra chat-size cap. llama-server's 16,384-token context check stays the limit. Item closed;
  KI-011 fixed.
- **B: the choices session 1 made in the 2026-12-12 core fixes.** Kept as built (each KI row says "kept, owner
  2026-12-15"):
  - B1: KI-003's content-hash upload names (`offline_ai_in_<hash>`).
  - B2: KI-003's deferred sweep (it waits while a ComfyUI run is in flight).
  - B3: the overwrite before delete (KI-003's ComfyUI files, KI-042's training photos).
  - B4: a page leave (a session wipe) doesn't stop a LoRA training (KI-002).
  - B5: the VLM's 10-minute linger after a wipe (KI-002).
  - B7: a Knowledge Base photo, video or audio file holds its model while it processes (KI-001).
  - B9: a dev-mode reload stops a training (KI-042).
  - B10: leaving the KB page mid-document keeps its models until it ends (KI-142).

  To build:
  - B6: Release VRAM stays the panic button. When any job is running, the page first asks "A job is running.
    Stop it and free the GPU?". Cancel does nothing; OK frees the GPU as before. With no job running, no question.
    **Built 2026-12-15:** the page reads `GET /api/jobs/running` (the running jobs' plain names). If that check
    itself fails, the button frees the GPU without asking, so the panic button never stops working. Since O, "OK"
    also stops every running job.
  - B8: the busy (503) message becomes plain, with no internal names, e.g. "Busy: the Video Studio face swap is
    still running. Try again when it finishes." The internal detail (model keys, product ids, what the load would
    unload) goes to the log only. Each job gets a plain, user-facing name. **Built 2026-12-15:** the names are in
    `backend/job_names.py` (from the pages' own words, e.g. "the Audio Studio music generation", "the Wedding
    song"); the exclusive-lock refusal (training, Wan) is plain too (KI-001, KI-133).
- **G (KI-157):** before a load outside ComfyUI (llama-server, faster-whisper, XTTS, ACE-Step), wait until ComfyUI is
  idle (its queue empty, nothing running) and its VRAM has dropped, up to 30 s: a config value with an
  `OFFLINE_AI_*` override. After the wait, go ahead whatever happened and let the existing out-of-memory handling
  deal with the rest. Log how long it waited. In mock mode, or with ComfyUI not started, don't wait at all.
  **Built 2026-12-15:** `config.COMFY_FREE_WAIT_S` (`OFFLINE_AI_COMFY_FREE_WAIT_S`, 30); the wait happens only when
  the Model Manager's `/free` went out while ComfyUI had a prompt running or queued (ComfyUI applies `/free` after
  that prompt), so a load after an idle ComfyUI never waits. Checking it on the card is DV-299.
- **I (KI-154):** a video face swap shows one named bar per pass, e.g. "Analysing faces 40/165", "Swapping faces
  40/165", "Restoring faces 40/165". The ETA restarts with each pass. The passes are named from the recipe's nodes
  (`reactor_video_faceswap.json`), not from the order of ComfyUI's progress events. Built 2026-12-15 (KI-154): the
  passes read "Loading frames", "Checking frames", "Analysing faces", "Swapping faces" and "Restoring faces", each
  with its own bar and ETA. Checking it on the card is DV-300.
- **J (KI-160):** a prompt counts as stalled when it has sat in ComfyUI's queue with nothing running and no progress
  for `COMFY_STALL_S` = 120 s (`OFFLINE_AI_COMFY_STALL_S`; 0 turns it off). A prompt queued behind a running one, or
  one loading a model, is not stalled. On a stall, fail the job with a plain message ("The image engine stopped
  responding. It has been restarted; please try again.") and log the detail; if the app started that ComfyUI,
  restart it so the next job works; if it is an outside ComfyUI the app reuses (KI-114), leave it running, fail the
  job and say ComfyUI needs a restart. Never retry the job by itself. **Built 2026-12-15** (KI-160): the driver
  reads `/queue` every 5 s while it waits; on the card (DV-301) a blocked worker failed the job 137 s after the
  request, the restart took 8 s, and the next Generate ran.
- **L (KI-165):** option (a): raise the `music` estimate to ~8.5 GB and lower `tts` to ~2.5 GB, from the
  measurements; ACE-Step's CPU offload stays off. **Built 2026-12-15:** `music` 8.5 GB, `tts` 2.5 GB, the tests and
  DV-205's note updated. Phase 5's verify script checked peaks against the old 4 GB music budget, which the new
  number can't meet, so its budget is now the 16 GB card.
- **K (KI-163):** sweep `make_inputs.sh`'s `empty_room.png` on 3 seeds (P7-06's included, if logged), each with and without "people, person, human figure, walking" added to `IMAGE_STUDIO_SWEEP_NEGATIVE_PROMPT`: 6 sweeps. Adopt the addition unless it visibly harms the room or the camera move in the "with" sweeps; keep the contact sheet in `~/bringup_inputs/`; record the outcome in KI-163 either way. **Done 2026-12-15** on machine 3: seed 0 is the recipe's own (P7-06's clip came out again frame for frame), plus 20261210 and 4242. Without the words someone walked in on all three; with them, seeds 0 and 4242 stayed empty and seed 20261210 had a woman standing at the left edge. The room was unharmed and the camera moved no less, so the words are adopted (KI-163 partly fixed, DV-302 partial; sheet in `~/bringup_inputs/ki163/`). What's left is item M.
- **M (KI-163's rest, KI-170):** "I don't want to use generative AI model for walk-through video." The camera sweep
  becomes a plain pan-and-zoom clip: every frame a moving crop of the real staged photo, nothing invented, no model.
  **Built 2026-12-15:** `virtual_staging/panzoom.py`, on the CPU, the same in mock and real mode. "Push in" (default,
  1.00 → 1.12), "Pan left to right" and "Pan right to left" (at 1.08), eased; 5 s at 30 fps, the photo's size up to
  1920 px, an mp4 (an animated WebP without ffmpeg). 1.7–8.8 s a clip on machine 3, the VRAM unchanged (DV-303).
- **N (Style):** filters instead of Wan. Six looks, the same in mock and real mode, on the CPU: cinematic film-look,
  watercolor, oil painting, ink comic, flat vector and cartoon (in anime's place), with no shimmer between frames and
  the audio kept; plus a ~3-hour test of FLUX keyframes carried over the clip with optical flow for Claymation, 3D
  animation and Anime, keeping only the looks that pass. **Built 2026-12-15:** `video_studio/filters.py` (DV-304).
  The test (nine runs, three clips a look; sheet and clips in `~/bringup_inputs/style_flux_test/`): **Anime is kept.**
  On the interview clips it reads as anime, keeps the room and the movement, and doesn't flicker or ghost; 5.5 s take
  8.5 minutes. On a close-up face it is a soft illustration rather than anime (DV-305). **3D animation is dropped:** it
  looks like 3D, but the crowd changes partway through the 2 s clip, the 5.5 s one gets cupboards that aren't there, with edges
  that bend as the man passes, and on the clip with cuts the embroidery turns into a doll's face. **Claymation is dropped:** it
  never looks like clay, only like a photo of another man, whose face doubles. `video_studio/redraw.py`.
  **After seeing the clips (2026-12-15),** the owner asked for one more round on two looks, each to be dropped if it
  didn't come right:
  - Anime, in at most an hour: the lettering that faded in on the bare wall, and the speaker's skin getting lighter. **Both
    are fixed and Anime stays** (KI-173, KI-177; the 5.5 s interview clip judged over its whole length:
    `~/bringup_inputs/style_flux_test_2/`). The clip with cuts didn't get worse: less flicker (1.6
    grey levels, was 2.1), skin as in the footage, fewer invented marks; thin bright rims around some dark stitches are new.
    What remains: the speaker's shirt gains a collar, his beard and
    hairline change a little over the clip, and the close-up in the clip with cuts still looks more like a soft
    illustration than anime.
  - Flat vector, one round: the face came out blotchy and the eyes nearly vanished. **Fixed, and it stays:** each area gets
    one hue, and eyes, brows and mouth are drawn on top of it. A second short round on the owner's word (2026-12-16) gave lit
    skin its own lightness back (KI-179; `~/bringup_inputs/style_filters/round3_*_vector.mp4`).

  With A–N done Wan2.2 left the code the same day. Its three model files
  (`engines/comfyui/ComfyUI/models/`: `clip/umt5-xxl-encoder-Q8_0.gguf` 6.04 GB, `unet/wan2.2-ti2v-5b-Q8_0.gguf` 5.40 GB,
  `vae/wan2.2_vae.safetensors` 1.41 GB; 12.85 GB together). Checked 2026-12-16: nothing in the app, its scripts, its
  recipes or ComfyUI's node packs names them, and there were no other copies. **Deleted from machine 3 on 2026-12-16 with
  the owner's OK.**
- **The look-around tour stays (2026-12-16).** It has FLUX Fill paint the walls the photo doesn't show, so the owner was
  asked whether M's "no generative AI" rule for the walk-through clip covers it too: it doesn't, the tour is kept. The
  page says that the AI invents those walls, and since 2026-12-16 an exported tour says it too, in a line above the view:
  "Made from photos. AI invented the parts the photos didn't show, such as walls, ceilings and floors." Tours exported
  before that don't have the line; export them again to add it.
- **O (KI-175):** Release VRAM stops every running job, on every page, the way leaving a page stops that page's jobs.
  **Built 2026-12-15:** the button cancels every open job before it frees the card (`job_context.cancel_all`), LoRA
  trainings and Knowledge Base documents included (a page leave spares those two: B4, B10), and documents still waiting
  their turn. Jobs that run on the CPU alone stop too. The page stays open, so it says "Stopped: Release VRAM freed the GPU.";
  finished results and uploads stay. On the card (2026-12-16, KI-175): an Anime clip stopped at 11.2 GB left the card at
  668 MiB after 5.7 s, and Multi-view stopped in its second angle at 444 MiB after 5.8 s; a novel (2.1 s), five pictures
  going into the Knowledge Base (1.0 s) and a LoRA training (1.1 s) left it at 4 MiB. Nothing was loaded again in the
  25–40 s watched.
  A song is the exception: the job stops at once, but ACE-Step's render can't be broken off, so the card empties when
  the render ends (25 s later for a 60 s song).
- **E, H and KI-049: approved, for the installs session** (recorded here, not built on this branch):
  - E: ACE-Step, XTTS-v2 and FluxGym are OK to install. The owner accepted the Coqui Public Model License for
    XTTS-v2 on 2026-12-15 (KI-098: set `COQUI_TOS_AGREED=1` in the start scripts or write `tos_agreed.txt`).
  - H (KI-153): the CUDA 13 curand package in ComfyUI's venv, for ReActor on the GPU, is OK. Install it once the
    bug-fix session has stopped using ComfyUI; then put the venv's `nvidia/cu13/lib` on ComfyUI's library path and
    time a swap on the card.
  - KI-049, option (c): clone `pzc163/Comfyui-CatVTON` at `6ffd4a4` (read its code first; don't install its
    requirements) and add it to `scripts/setup_comfyui_linux.sh`; build detectron2 + DensePose from source into
    ComfyUI's venv (a CPU build); patch SCHP's InPlaceABN; rebuild `tryon_mask.json`. Time-boxed: stop and ask if
    detectron2 won't build or anything else has to be installed; if it can't be made to work, hide the Auto mask
    button and close KI-049 as won't-fix. Report whether a Windows path looks feasible.
  - **Done 2026-12-15 on machine 3:** H (`nvidia-curand==10.4.5.76`, KI-153 fixed), XTTS-v2 (coqui-tts from idiap's
    commit `7d547ee`, since 0.28.0 fails with transformers ≥ 5.24; `COQUI_TOS_AGREED=1` in `config.set_offline_env`
    and both start scripts), ACE-Step (`2571b81`, `--no-deps`, plus the seven packages its pipeline imports) and
    FluxGym (its own venv; torch 2.6.0 cu124 instead of the README's cu121, whose newest torch, 2.5.1, is too old
    for FluxGym's own pins). No pin in `env/` moved. One choice came out of it: L (KI-165).

### KI-049: what option (c) needs (2026-12-15; answered, tried, closed as won't fix)

Reading `pzc163/Comfyui-CatVTON` at `6ffd4a4` before installing anything showed two things the approval doesn't
cover. Nothing has been installed for it; the pack isn't cloned into `custom_nodes`.

- The pack imports `accelerate` at module level (`utils.py`, `model/pipeline.py`), and ComfyUI's venv doesn't have
  it.
- detectron2 (v0.6, built from source) and DensePose need eight Python packages the venv lacks: fvcore, iopath,
  pycocotools, termcolor, tabulate, hydra-core, black and tensorboard. These are the same packages as in the pack's
  `requirements.txt`, which the approval said not to install as a file; they would go in one by one, pinned, with the
  venv's freeze as constraints, like every other install.

Machine 3 has gcc 9.4 and no `nvcc`, so detectron2 would be a CPU build, as planned. Windows looks harder: detectron2
has no official Windows support and its build needs the MSVC build tools, so that path should be tried on the
Windows machine before it is promised.

**The owner's answer (2026-12-15):** install them, pinned, into ComfyUI's venv only, and carry on; if anything more
is needed or the build fails, take the fallback without asking.

**What happened (2026-12-15):** the nine packages (19 with their own dependencies) installed cleanly with no existing
version moved. detectron2 (main at `120de07`, from source, CPU build) then failed in 8 s: torch 2.15 compiles
extensions as C++20, and Ubuntu 20.04's gcc 9.4 can't (`<compare>` is missing). A newer compiler was outside the
approval, so the fallback applied: the Try-On page no longer offers the Automatic mask or its preview (the painted
mask works as before), KI-049 is closed as won't fix, DV-098 is retired, and the 19 packages were removed again.
The DensePose and SCHP model files were unused from then on, and were deleted on 2026-12-17. Windows looks
no better (`KNOWN_ISSUES.md` KI-049).

## 1. KI-125: Place My Furniture in a small box

**Context.** Place pastes the uploaded piece into the box, then a blend pass (FLUX Fill + IP-Adapter v2)
redraws it to match the room. At the default denoise 0.65, a small box (3.4 % of a 1024×768 room) turned
the armchair into a legless yellow shell. The default box (12.8 %) and a large one (26.6 %) keep the chair.
At 0.45 the small box gives a natural armchair on four legs; 0.30 looks pasted on.
Sheet: `KI-125_place_small_denoise.png`.

**Approved.** 0.45 for small boxes only; 0.65 stays for the rest.

**Steps.**
1. Sheet: the armchair on the empty living room (the inputs in `queue_staging.sh`, lines 28–29), seed
   20261210, at `OFFLINE_AI_IMAGE_STUDIO_PLACE_IDENTITY_DENOISE` 0.65 and 0.45, in two medium boxes: about
   6 % (`--mask-box 0.36,0.60,0.56,0.92`) and about 9 % (`--mask-box 0.33,0.58,0.59,0.93`). Add the
   existing 3.4 % and 12.8 % results so the sheet spans every size.
2. Propose the threshold (the box's share of the picture) and wait for the owner's OK.
3. Build it: a small-box threshold and a small-box denoise in `config.py` (both with env overrides, next to
   `IMAGE_STUDIO_PLACE_IDENTITY_DENOISE`); `place_furniture.py` (where it sets `blend_denoise`) picks the
   denoise by the box's area. Tests for both sides of the threshold.
4. Confirm through the app on the small box, then mark KI-125 fixed.

## 2. KI-123: the child face ignores the age

**Dropped 2026-12-12:** the owner asked for child face to be removed, so there is nothing to build.
Kept for history.

**Context.** The blend of the two made parents works, but the age barely changes anything: age 2 comes out
about 10–12, and ages 8 and 15 look like the same teenager. The two PuLID identity passes (weight 0.9 each)
hold the adults' faces over the age words. Lower weights (0.6, 0.4) make the face only slightly younger,
and ages 2 and 8 still match. Sheet: `KI-123_childface_pulid_weights.png`.

**Current.** Both `ApplyPulidFlux` nodes in `childface.json` run from `start_at` 0.0 to `end_at` 1.0 (not an
app setting today). The age words come from `IMAGE_STUDIO_CHILDFACE_AGE_BANDS` and
`IMAGE_STUDIO_CHILDFACE_PROMPT_TEMPLATE` in `config.py`.

**Approved.** Build the sheet; the owner chooses.

**Steps.**
1. Sheet: the made parents `face_a.png` and `face_b.png` (in `~/bringup_inputs/stage2/inputs/`, as in
   `queue_faceswap.sh`), seed 20261210, ages 2, 8 and 15, PuLID `start_at` 0.0, 0.2 and 0.3, each with the
   current age words and with stronger ones for each band (for example "a toddler with a baby face, chubby
   cheeks, a small nose" at age 2). Change `start_at` in a copy of the recipe outside the repo. About 170 s
   an image.
2. Show the sheet. Then build what the owner picks: a `start_at` setting with an env override, and the new
   age words. Add tests, confirm through the app, and update DV-121 and KI-123.

## 3. KI-129: Storyforge's photoreal style looks like CGI

**Dropped 2026-12-12:** the owner asked for Storyforge Studio to be removed, so there is nothing to build.
The two sheets (`KI-129_photoreal_film.png`, `KI-129_photoreal_film2.png`) were built; the owner's last yes or
no on the film LoRA is moot. Kept for history.

**Context.** The photoreal style draws a glossy 3D cartoon, close to pixar_3d. Cinematic, with the same
story and seed, looks like a photograph. Wording alone helped only partly: "a wildlife photograph, shot on
a DSLR, ..." gives real fur and depth of field but keeps the big cartoon eyes. Sheet:
`KI-129_storyforge_photoreal_suffix.png`.

**Current.** `STORYFORGE_STYLES["photoreal"]`: `flux_realism_lora.safetensors` at 0.9, suffix "realistic
photorealistic illustration, natural lighting, detailed, lifelike, high dynamic range".

**Approved.** Build the sheet: the cinematic film LoRA (`flux_cinematic_lora.safetensors`, trigger
"flmft photo style") for photoreal, with photographic natural-light wording instead of cinematic's
dramatic grading. The owner chooses.

**Steps.**
1. Sheet: the same story as `scripts/test_storyforge_ip.py --style photoreal`, three pages (page 1 runs on
   fp8; pages 2 and 3 add the IP-Adapter on Q5_K_S, so they have to be on the sheet), comparing the current
   style, the film LoRA with the new wording, and cinematic for reference. Keep the wording general (no
   "fur"): stories have people as well as animals. `~/bringup_inputs/stage2/tools/sf_photoreal_variants.py`
   swaps the suffix for page 1; extend it to the LoRA and to three pages.
2. Show the sheet. Build the owner's pick in `STORYFORGE_STYLES`, add a test that pins the chosen LoRA and wording
   (no test covers photoreal today), and update DV-228 and KI-129.

## 4. DV-134: four style presets look like the modern room

**Context.** All ten presets furnish the same empty room coherently. Industrial, mid-century, coastal and
bohemian read as their style, and minimalist is sparse. Scandinavian, farmhouse, luxury and traditional
come out as the modern room with small touches and the same beige sofa. Every prompt also carries the
default palette, "a warm neutral palette of beige, cream, taupe and soft grey". Sheet:
`DV-134_presets.png`.

**Current.** `IMAGE_STUDIO_STAGING_DEFAULT_PALETTE` is `neutral`. The presets in
`IMAGE_STUDIO_STAGING_STYLE_PRESETS` are prompt-only, with no LoRA.

**Approved.** Build the sheet: the default palette as `none` ("No preference"). If presets are still weak,
a second sheet with stronger words for them. The owner chooses.

**Steps.**
1. Sheet: the empty living room, seed 20261210, scandinavian, farmhouse, luxury and traditional with
   `--palette none` (`test_staging.py furnish --style scandinavian --palette none --refine 3
   --refine-same-seed --refine-styles farmhouse luxury traditional`; each refine keeps the palette), beside the same presets with `neutral` from `DV-134_presets.png`.
2. If any is still weak, a second sheet with stronger words for it.
3. Show the sheets. Build the owner's pick, then update the tests and DV-134.

## 5. KI-121: Edit follows the photo over a short prompt

**Context.** On a made café portrait, replace-background with "a sunlit beach at golden hour" drew another
café (two seeds). A full-sentence prompt that also describes the person got half a sunset sea, with the
café window still on the other side. Inpaint works when the mask covers the object. The prompt reaches the
sampler, so it isn't a wiring fault: the scene around the person pulls Fill back indoors.

**Approved.**
- **Do:** a hint in the Edit pane for replace-background and inpaint, such as "Describe the whole new
  scene, including the person". It changes no pictures.
- **Sheet → owner:** `replacebg.json` inverts BiRefNet's subject mask with no grow or feather. Try growing
  and feathering the background mask in towards the person, so less of the old room stays around them, on
  `swap_target.png` with the short and the full prompts (as in `queue_edit2.sh`), seeds 20261210 and 4242.

**Steps.** Add the hint (frontend Edit pane; a frontend test if the page has one), then build the sheet,
show it and build the owner's pick. Update KI-121.

## 6. KI-127: the sweep reloads the wrong base

**Context.** The camera sweep unloads the image model for Wan, then reloads `IMAGE_STUDIO_SWEEP_RELOAD_KEY`
(`image_control`). Since KI-109, furnish, restyle, touch-up and Place run on `image_place`, so the next step
swaps bases again and the VRAM meter shows the wrong base in between. Pictures are not affected.

**Approved (Do).** Reload whichever base was loaded before the sweep (the job's `model_swap.before`, the
list of models loaded when the sweep started).

**Steps.** In `virtual_staging/service.py` `_swap_back_from_sweep`, reload the Flux base(s) in `before`
(not Wan). When none was loaded, reload nothing. An explicit `OFFLINE_AI_IMAGE_STUDIO_SWEEP_RELOAD_KEY` still
overrides (`""` reloads nothing). Tests: after a furnish it reloads `image_place`; after an exterior,
`image_control`; with nothing loaded, nothing; the override wins. Optionally, one real sweep after a furnish
(about 5 min) to see `reloaded_on_return` = `image_place`. Mark KI-127 fixed.

## 7. KI-109's exterior part: curb appeal does nothing

**Context.** Exterior keeps the house on its lines, but the lawn stays brown or breaks into clumps and the
sky stays grey. The facade gets cleaned even when only the lawn is ticked. The lawn and sky choices only
add prompt words; two jobs on one house differ by about 1.5/255. On the pod the owner kept this recipe
after per-pixel denoise and a lower guidance failed.

**Approved.** A sheet of Fill bands, the approach that fixed furnish: FLUX Fill on a band at the bottom
for the lawn and one at the top for the sky, the house left as it is. The owner chooses.

**Ask first.**
- If the bands cut through trees or roofs, the next step is a lawn/sky segmentation model for exact
  masks. That is a new model download and needs the owner's OK.
- Hiding or relabelling the lawn and sky choices until one of these works is not decided. Ask when
  showing the sheet.

**Steps.**
1. Sheet: `house_exterior.png` and `house_exterior2.png` (the inputs in `queue_staging.sh`, lines 21–24),
   seeds 20261210 and 4242, with the current `exterior.json` beside a Fill-band recipe built from
   `fill_band.json` (a copy outside the repo).
2. Show it. Build the owner's pick, then update DV-140 and KI-109.

## 8. KI-116: ComfyUI re-encodes under RAM pressure on Linux

**Context.** ComfyUI's default cache counts the page cache of model files it has read as used memory
inside a Linux cgroup (31 GB on the pod and on machine 2). Under that pressure each refine reloaded and
re-encoded: 202–220 s against 101 s. Pictures and VRAM are not affected. Without pressure, the default
cache and `--cache-classic` both took 101 s per refine.

**Approved.** Keep ComfyUI's default cache as the app default (`COMFY_EXTRA_ARGS` empty). On Linux test
machines, set `OFFLINE_AI_COMFY_EXTRA_ARGS` for that machine if it gets in the way.

**Steps.** Nothing to build now. On the final machine, run the ten-preset staging run (as in
DV-134) and check the refine times. Close KI-116 if it doesn't happen there; bring it back to the owner if
it does.

## 9. Leftover files to delete

**Approved (Do).**
- The two stub LoRAs a test left before the KI-120 fix: `backend/products/image_studio/loras/hero.json`,
  `hero.safetensors`, `hero-ff0f9c.json` and `hero-ff0f9c.safetensors` (74-byte fakes, git-ignored,
  machine 2 only). They appear in the app's LoRA pickers.
- facexlib's own copies of its three weights, downloaded before the KI-119 patch:
  `engines/comfyui/venv/lib/python3.12/site-packages/facexlib/weights/` `detection_Resnet50_Final.pth`,
  `parsing_parsenet.pth` and `parsing_bisenet.pth` (about 248 MB). The patched pack reads the copies in
  `engines/comfyui/ComfyUI/models/facedetection/`. The production machine won't have the venv copies, so
  keeping them here could hide a missing patch. (The PuLID-Flux pack and its patch went with child face on
  2026-12-12, so nothing reads these copies now; the deletion still stands.)

**Steps.** Check with `cmp` that each venv copy matches the one in `models/facedetection/`, then delete
them. Confirm the stubs are gone from the LoRA list. Run one face swap and one Edit face restore and check
that ComfyUI's log has no download line. Record it in `BRINGUP_LOG.md`.
