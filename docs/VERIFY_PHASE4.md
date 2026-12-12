# Verify Phase 4 — retired

Phase 4 built two Image Studio modes, and both were removed after they were built (owner
decisions):

- the **rPPG** heart-rate mode on 2026-12-08 (its checks P4-06…P4-10, ledger rows DV-171…DV-175);
- **Image-to-3D** (TripoSR: one object photo → a `.glb`/`.obj` mesh and a three.js turntable) on
  2026-12-12 (its checks P4-01…P4-05, its ledger rows DV-166…DV-170 and DV-176…DV-178).

So Phase 4 has nothing left to verify. `scripts/verify_phase4.py` and `tests/test_verify_phase4.py`
were deleted with Image-to-3D, and the ledger rows above are marked `➖ retired` in
`docs/DEFERRED_VERIFICATION.md`. The build record is `dev_phases/PHASE_4_IMAGE3D_RPPG.md`; the
checklist as it stood before the removal is in the git history (this file at commit `49d95f0`).

Go on with `docs/VERIFY_PHASE5.md` once `VERIFY_PHASE0.md` … `VERIFY_PHASE3.md` are green.
