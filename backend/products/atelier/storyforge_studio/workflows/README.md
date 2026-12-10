# Storyforge Studio — illustration workflows (Task 6.4)

Per-page Flux recipes for the **cross-page character-consistency stack**
(`01_PROJECT_DESIGN.md` §7.2 item 6 / §4.2b). `backend/products/atelier/
storyforge_studio/illustrate.py` picks ONE of these four recipes per page from
`(has_character_lora, has_ip_adapter)` and injects parameters by node
`_meta.title` via `backend.comfy_driver` (blind-authored from the design doc;
node class names + published filenames are reconciled in Phase 8 —
`docs/DEFERRED_VERIFICATION.md`).

## The four recipes

| File | Base | Style LoRA | Character LoRA | IP-Adapter | When |
|------|------|:---:|:---:|:---:|------|
| `illustrate.json` | **fp8** (`image_primary`) | ✅ | — | — | character-free page, or the FIRST character page (no reference yet) |
| `illustrate_char.json` | **fp8** (`image_primary`) | ✅ | ✅ | — | first character page WITH an uploaded character LoRA |
| `illustrate_ip_q5ks.json` | **Q5_K_S** (`image_control`) | ✅ | — | ✅ | subsequent character pages (reference accepted) |
| `illustrate_char_ip_q5ks.json` | **Q5_K_S** (`image_control`) | ✅ | ✅ | ✅ | subsequent character pages WITH a character LoRA |

**The fp8 → Q5_K_S switch (§4.2b).** Storyforge runs on **fp8**; *when the
IP-Adapter is stacked* the page drops to **GGUF Q5_K_S** — fp8 + IP-Adapter busts
16GB, Q5_K_S + IP-Adapter fits (§4.3). The switch is deterministic (not an OOM
fallback) and is logged by `illustrate.select_base()`. In a normal book page 1
renders on fp8 (no reference → no IP-Adapter) and pages 2..N on Q5_K_S (IP-Adapter
locked to the first accepted character image) — so the switch is plainly visible
in the log.

## Injection targets (addressed by `_meta.title`, identical across variants)

| Title | Node | Injected |
|-------|------|----------|
| `Positive Prompt` | `CLIPTextEncode` | `text` — canonical character block(s) (verbatim) + scene + style suffix |
| `Negative Prompt` | `CLIPTextEncode` | `text` — `STORYFORGE_NEGATIVE_PROMPT` |
| `Flux Guidance` | `FluxGuidance` | `guidance` |
| `Sampler` | `KSampler` | `seed` (the fixed per-character-family seed), `steps`, `denoise` |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` |
| `Load Style LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` — the chosen style (`STORYFORGE_STYLES`) |
| `Load Character LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` — *(`_char` variants)* the uploaded/trained LoRA |
| `Reference Image` | `LoadImage` | `image` — *(`_ip_q5ks` variants)* the first accepted character image (uploaded by path) |
| `Load IP-Adapter` | `LoadFluxIPAdapter` | `ipadatper` (sic) — *(`_ip_q5ks` variants)* `STORYFORGE_IP_ADAPTER`, XLabs v2 `flux-ip-adapter-v2.safetensors` since 2026-12-10 (KI-089) |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` — *(`_ip_q5ks` variants)* `STORYFORGE_IP_ADAPTER_WEIGHT` |

The style LoRA files ship in the offline bundle (`config.COMFY_AUX_MODEL_FILES`);
the **uploaded** character LoRA is runtime state, so `illustrate.py` passes its
filename via `run_workflow(extra_known_models=...)` — exactly as Image Studio's
Custom-Subject inference (`subject_infer.py`) does. The T5/CLIP/VAE, IP-Adapter,
and CLIP-vision loaders reuse the same shared aux files as `generate_ref*.json`.
