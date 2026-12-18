"""Offline packaging — model downloader (Task 0.12).

Runs on the **dev machine (with internet)** to fetch every model weight the
project needs into the two shared caches that get copied to the offline
production machine as-is:

* GGUF files (the VLM backbone + its mmproj vision projector) -> ``models_gguf/``
  (``config.MODELS_GGUF_DIR``). ComfyUI's models are
  ``scripts/download_comfy_models.py``'s;
* everything the Hugging Face / faster-whisper loaders resolve from the HF
  cache (bge-m3 embeddings, faster-whisper large-v3, later Flux, XTTS, ...)
  -> the single shared ``HF_HOME`` cache (``config.HF_HOME_DIR``).

Through **Phase 1** the required set is exactly three models
(01_PROJECT_DESIGN.md "Master Download List"):

    | Job                    | Repo                                        |
    |------------------------|---------------------------------------------|
    | VLM brain (all text +  | ggml-org/Qwen2.5-VL-7B-Instruct-GGUF        |
    | vision)                |   Q4_K_M backbone + mmproj-f16 -> models_gguf/ |
    | RAG text embeddings    | BAAI/bge-m3                    -> HF_HOME    |
    | Transcription (STT)    | Systran/faster-whisper-large-v3 -> HF_HOME   |

``--phase N`` downloads the cumulative set for phases 0..N, so the same
script extends as later phases add models (Phase 2's gated Flux stack is
scaffolded below and refined when that phase is built).

Usage (from the repo root)::

    python scripts/download_all.py --phase 1            # fetch through Phase 1
    python scripts/download_all.py --phase 1 --dry-run  # preview only, no network
    python scripts/download_all.py --check-only         # integrity check on-disk
    python scripts/download_all.py --list               # alias for --dry-run
    python scripts/download_all.py --phase 1 --packs    # + the optional visual
                                                        #   packs (Task 0.13)
    python scripts/download_all.py --packs --only siglip --only colqwen  # packs only

Sandbox note (dev_phases/01_SANDBOX_WORKFLOW.md §5): download/packaging
tasks are **authored and dry-run-tested** in Claude Code on web — the real
network fetch happens at the start of Phase 8. ``--dry-run`` needs no GPU,
no weights, and (deliberately) no ``huggingface_hub`` install: it validates
the repo ids / target paths / gated notes syntactically and prints exactly
what a real run would fetch. ``--check-only`` just stats the filesystem.
Only a bare run (no ``--dry-run``) touches the network and imports
``huggingface_hub``.

GATED repos (Phase 2+: FLUX.1-dev, FLUX.1-Fill-dev) require a **one-time**
Hugging Face login *and* license acceptance on the model page before they
can be fetched — see ``print_gated_help()`` and docs/INSTALL_LINUX.md §4b.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Allow `python scripts/download_all.py` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Importing backend.config forces the OFFLINE switches on (HF_HUB_OFFLINE=1)
# — that is correct for the *app* but wrong for this *dev-machine downloader*.
# We only flip them back OFF inside enable_network() (called just before a
# real fetch), never at import time, so merely importing this module (e.g. in
# the pytest suite) leaves the process's offline state exactly as the app set
# it and never enables the network as a side effect.
from backend import config  # noqa: E402
from scripts import model_store  # noqa: E402

# Hugging Face repo id shape: "owner/name" with the usual id characters. Used
# by --dry-run to validate every entry syntactically without a network call.
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

# Highest phase the manifest currently scaffolds. Phases beyond this simply
# resolve to "everything known" (monotonic), so `--phase 9` never under-fetches.
MAX_KNOWN_PHASE = 7

# The tokenizers kohya's FLUX trainer loads by hub id (sd-scripts
# library/strategy_flux.py), fetched into the shared HF cache (KI-166).
FLUXGYM_CLIP_TOKENIZER_REPO = "openai/clip-vit-large-patch14"
FLUXGYM_T5_TOKENIZER_REPO = "google/t5-v1_1-xxl"

PHASE_TITLES: dict[int, str] = {
    0: "Foundation",
    1: "Text Hub",
    2: "Image Studio core (ComfyUI files: scripts/download_comfy_models.py)",
    3: "Virtual Staging",
    4: "adds nothing: rPPG and Image-to-3D were removed",
    5: "Audio Studio",
    6: "Atelier",
    7: "Video Studio",
}


# ---------------------------------------------------------------------------
# Manifest data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GgufFile:
    """One GGUF file fetched into ``models_gguf/`` by exact filename.

    ``repo_candidates`` is an ordered list of filenames to try in the repo
    (the first that resolves wins) — a hedge against the exact published name
    differing from what the app expects (e.g. the mmproj file may be
    published as ``mmproj-...-f16.gguf`` rather than ``...-mmproj-f16.gguf``).
    Whatever resolves is saved/renamed to ``local_name`` so it lands at the
    path ``backend/config.py`` (and ``vlm.py``) expects.
    """

    local_name: str
    repo_candidates: tuple[str, ...]
    approx_bytes: int
    min_bytes: int


@dataclass(frozen=True)
class SnapshotSentinel:
    """A large file expected inside a snapshot, used for the integrity check.

    ``names`` are candidate relative names (any one satisfies the check — e.g.
    a repo may ship ``pytorch_model.bin`` or ``model.safetensors``).
    """

    names: tuple[str, ...]
    approx_bytes: int
    min_bytes: int


@dataclass(frozen=True)
class RepoFile:
    """One file fetched from a repo to an exact path (kind ``repo_files``), for
    engines that read a fixed file path rather than the HF cache (FluxGym's
    models/). With ``url`` it comes from there instead of Hugging Face, and
    ``sha256`` says what it must be."""

    repo_path: str
    dest: Path
    approx_bytes: int
    min_bytes: int
    url: str = ""
    sha256: str = ""


@dataclass(frozen=True)
class ModelDownload:
    """One row of the download plan."""

    key: str
    title: str
    repo_id: str
    kind: str  # "gguf_files" | "hf_snapshot" | "repo_files"
    phase_introduced: int
    license: str
    gated: bool = False
    scaffold: bool = False
    pack: bool = False  # an OPTIONAL visual pack (Task 0.13), fetched via --packs
    notes: str = ""
    # kind == "gguf_files"
    dest_dir: Path | None = None
    gguf_files: tuple[GgufFile, ...] = field(default_factory=tuple)
    # kind == "hf_snapshot"
    hf_home: Path | None = None
    allow_patterns: tuple[str, ...] | None = None
    ignore_patterns: tuple[str, ...] | None = None
    sentinels: tuple[SnapshotSentinel, ...] = field(default_factory=tuple)
    # kind == "repo_files"
    files: tuple[RepoFile, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FileExpectation:
    """A single file the integrity check verifies (concrete path or a glob)."""

    label: str
    approx_bytes: int
    min_bytes: int
    path: Path | None = None
    glob_root: Path | None = None
    glob_patterns: tuple[str, ...] = ()

    def resolve(self) -> Path | None:
        """Return the concrete on-disk file, or None if it isn't there."""
        if self.glob_root is not None:
            for pattern in self.glob_patterns:
                matches = sorted(self.glob_root.glob(pattern))
                if matches:
                    return matches[0]
            return None
        if self.path is not None and self.path.is_file():
            return self.path
        return None


@dataclass(frozen=True)
class CheckResult:
    label: str
    ok: bool
    actual_bytes: int | None
    approx_bytes: int
    min_bytes: int
    detail: str


# ---------------------------------------------------------------------------
# Manifest construction (pure — no filesystem, no network)
# ---------------------------------------------------------------------------


def build_manifest(
    models_gguf_dir: Path | None = None,
    hf_home_dir: Path | None = None,
) -> list[ModelDownload]:
    """Build the full download manifest, tagged by the phase that introduces
    each model. Paths default to ``backend.config`` so the download targets
    match exactly what the app loads.
    """
    models_gguf_dir = models_gguf_dir or config.MODELS_GGUF_DIR
    hf_home_dir = hf_home_dir or config.HF_HOME_DIR

    manifest: list[ModelDownload] = []

    # --- Phase 0/1: the VLM brain (two GGUF files) --------------------------
    # Local filenames are pinned to what backend.config (and vlm.py) expect,
    # so the fetched files land at config.VLM_BACKBONE_PATH / VLM_MMPROJ_PATH.
    manifest.append(
        ModelDownload(
            key="vlm",
            title="VLM brain — Qwen2.5-VL-7B-Instruct (GGUF Q4_K_M + mmproj-f16)",
            repo_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
            kind="gguf_files",
            phase_introduced=0,
            license="Apache-2.0",
            gated=False,
            dest_dir=models_gguf_dir,
            gguf_files=(
                GgufFile(
                    local_name=config.VLM_BACKBONE_PATH.name,
                    # ggml-org publishes the backbone under this exact name.
                    repo_candidates=(config.VLM_BACKBONE_PATH.name,),
                    approx_bytes=4_680_000_000,   # ~4.7 GB (design doc)
                    min_bytes=4_000_000_000,
                ),
                GgufFile(
                    local_name=config.VLM_MMPROJ_PATH.name,
                    # The mmproj filename is the most likely to differ between
                    # the app's expectation and the published name —
                    # try the common variants, first hit wins, then rename.
                    repo_candidates=(
                        config.VLM_MMPROJ_PATH.name,             # ...-mmproj-f16.gguf
                        "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf",  # prefix style
                        "mmproj-F16.gguf",
                        "Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf",
                    ),
                    approx_bytes=1_350_000_000,   # ~1.35 GB (design doc)
                    min_bytes=900_000_000,
                ),
            ),
            notes=(
                "Two files, same folder. Served by llama.cpp (GGUF + mmproj). "
                "Verify the exact published mmproj filename in Phase 8 (row "
                "DV-026) — the loader falls back through the candidate names."
            ),
        )
    )

    # --- Phase 0/1: bge-m3 embeddings (HF snapshot -> shared cache) ---------
    manifest.append(
        ModelDownload(
            key="embeddings",
            title="RAG text embeddings — BAAI/bge-m3 (CPU)",
            repo_id="BAAI/bge-m3",
            kind="hf_snapshot",
            phase_introduced=0,
            license="MIT",
            gated=False,
            hf_home=hf_home_dir,
            sentinels=(
                SnapshotSentinel(
                    names=("pytorch_model.bin", "model.safetensors"),
                    approx_bytes=2_270_000_000,  # ~2.27 GB dense weights
                    min_bytes=2_000_000_000,
                ),
            ),
            # KI-300 (the owner's answer CS): the repo also ships an ONNX copy of
            # the model (onnx/, 2.27 GB) that nothing loads.
            ignore_patterns=("onnx/*",),
            notes="Loaded on CPU by sentence-transformers from the shared HF cache.",
        )
    )

    # --- Phase 0/1: faster-whisper large-v3 (HF snapshot -> shared cache) ---
    manifest.append(
        ModelDownload(
            key="stt",
            title="Transcription — Systran/faster-whisper-large-v3",
            repo_id="Systran/faster-whisper-large-v3",
            kind="hf_snapshot",
            phase_introduced=0,
            license="MIT",
            gated=False,
            hf_home=hf_home_dir,
            sentinels=(
                SnapshotSentinel(
                    names=("model.bin",),
                    approx_bytes=3_090_000_000,  # ~3.09 GB CTranslate2 weights
                    min_bytes=2_800_000_000,
                ),
            ),
            notes="CTranslate2 model; faster-whisper resolves it from the shared HF cache.",
        )
    )

    # --- Phase 2 (scaffold): the gated Flux image stack --------------------
    # Included now so `--phase 2` genuinely extends the plan AND the GATED
    # login/license path has a real target to exercise. Exact fp8 source repo
    # + filenames are refined when Phase 2 (Image Studio) is built — hence
    # scaffold=True and no size assertions (integrity checks presence only).
    manifest.append(
        ModelDownload(
            key="image_primary",
            title="Image base (primary + training) — FLUX.1-dev fp8",
            repo_id="black-forest-labs/FLUX.1-dev",
            kind="hf_snapshot",
            phase_introduced=2,
            license="FLUX.1-dev Non-Commercial License",
            gated=True,
            scaffold=True,
            hf_home=hf_home_dir,
            sentinels=(),  # refined in Phase 2 (fp8 file may come from a quant repo)
            notes=(
                "GATED — accept the license at huggingface.co/black-forest-labs/"
                "FLUX.1-dev and log in first. The fp8 inference file / source "
                "repo is pinned when Phase 2 is built."
            ),
        )
    )
    manifest.append(
        ModelDownload(
            key="image_inpaint",
            title="Inpaint/outpaint/try-on base — FLUX.1-Fill-dev",
            repo_id="black-forest-labs/FLUX.1-Fill-dev",
            kind="hf_snapshot",
            phase_introduced=2,
            license="FLUX.1-dev Non-Commercial License",
            gated=True,
            scaffold=True,
            hf_home=hf_home_dir,
            sentinels=(),
            notes=(
                "GATED — accept the license at huggingface.co/black-forest-labs/"
                "FLUX.1-Fill-dev and log in first."
            ),
        )
    )

    # --- Phase 2: FluxGym's T5-XXL (Custom-Subject training, Task 2.7) -------
    # kohya trains with the fp16 T5 safetensors; the ComfyUI inference bundle
    # only has the Q5_K_M GGUF. The fp8 base, CLIP-L and VAE are the ComfyUI
    # files (link or point at them, docs/FLUXGYM_SETUP.md).
    manifest.append(
        ModelDownload(
            key="fluxgym_t5",
            title="LoRA training — T5-XXL fp16 text encoder for FluxGym/kohya",
            repo_id="comfyanonymous/flux_text_encoders",
            kind="repo_files",
            phase_introduced=2,
            license="Apache-2.0 (T5)",
            files=(RepoFile("t5xxl_fp16.safetensors", config.FLUXGYM_T5XXL,
                            approx_bytes=9_790_000_000, min_bytes=9_000_000_000),),
            notes="Read only while caching text embeddings at the start of a run (RAM, not VRAM).",
        )
    )
    # kohya also loads the CLIP-L and T5 TOKENIZERS by hub id (sd-scripts
    # library/strategy_flux.py: CLIP_L_TOKENIZER_ID, T5_XXL_TOKENIZER_ID), not
    # from the files above. The trainer inherits the app's HF_HOME and offline
    # mode, so their files must already be in the shared cache, or every run
    # fails at start with "Can't load tokenizer" (KI-166). Tokenizer files only.
    for key, repo_id, patterns, sentinel, approx, minimum in (
        ("fluxgym_clip_tokenizer", FLUXGYM_CLIP_TOKENIZER_REPO,
         ("vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "config.json"), "vocab.json", 961_143, 900_000),
        ("fluxgym_t5_tokenizer", FLUXGYM_T5_TOKENIZER_REPO,
         ("spiece.model", "tokenizer_config.json", "special_tokens_map.json", "config.json"),
         "spiece.model", 791_656, 700_000),
    ):
        manifest.append(
            ModelDownload(
                key=key,
                title=f"LoRA training — {repo_id} tokenizer for kohya (a few MB)",
                repo_id=repo_id,
                kind="hf_snapshot",
                phase_introduced=2,
                license="MIT (CLIP)" if "clip" in key else "Apache-2.0 (T5)",
                hf_home=hf_home_dir,
                allow_patterns=patterns,
                sentinels=(SnapshotSentinel(names=(sentinel,), approx_bytes=approx, min_bytes=minimum),),
                notes="Tokenizer files only; kohya reads them by hub id at the start of every run.",
            )
        )

    # (Phase 4's TripoSR files went with Image-to-3D on 2026-12-12.)

    # --- Phase 5: Audio Studio ----------------------------------------------
    # XTTS-v2: coqui-tts (0.28) resolves "tts_models/.../xtts_v2" to the HF repo
    # tts-hub/XTTS-v2 with snapshot_download (same ignore list), so it reads the
    # shared HF cache. Its licence (CPML) is accepted by the app
    # (COQUI_TOS_AGREED=1, KI-098).
    manifest.append(
        ModelDownload(
            key="xtts",
            title="Text -> speech / voice cloning — XTTS-v2 (tts-hub/XTTS-v2)",
            repo_id="tts-hub/XTTS-v2",
            kind="hf_snapshot",
            phase_introduced=5,
            license="Coqui Public Model License (non-commercial)",
            hf_home=hf_home_dir,
            ignore_patterns=("samples/*", "dvae.pth"),
            sentinels=(SnapshotSentinel(names=("model.pth",), approx_bytes=1_870_000_000,
                                        min_bytes=1_700_000_000),),
        )
    )
    # ACE-Step: ACEStepPipeline(checkpoint_dir=<HF hub cache>) snapshot_downloads
    # this id into that cache dir, and offline reads it back from there. The repo
    # now redirects to ACE-Music/ACE-Step-v1-3.5B; the cache keeps the id asked for.
    manifest.append(
        ModelDownload(
            key="music",
            title="Music — ACE-Step v1 3.5B",
            repo_id=config.AUDIO_STUDIO_ACE_MODEL_ID,
            kind="hf_snapshot",
            phase_introduced=5,
            license="Apache-2.0",
            # config.AUDIO_STUDIO_ACE_CHECKPOINT_DIR defaults to <HF_HOME>/hub.
            hf_home=hf_home_dir,
            sentinels=(SnapshotSentinel(names=("ace_step_transformer/diffusion_pytorch_model.safetensors",),
                                        approx_bytes=6_610_000_000, min_bytes=6_000_000_000),),
        )
    )

    # --- Phase 6: Atelier ---------------------------------------------------
    # Chinese, Japanese and Korean on wedding invitations (KI-203). The two small
    # fonts next to it are in the repository; this one is 26 MB. Without it the app
    # uses the system's fonts.
    noto_commit = "9b0f1436e455d902de067a2501422e5dc71ad16b"  # release Serif2.003
    noto_path = "Serif/OTC/NotoSerifCJK-Regular.ttc"
    manifest.append(
        ModelDownload(
            key="invitation_fonts",
            title="Wedding invitations — Noto Serif CJK, the font for Chinese, Japanese and Korean",
            repo_id="notofonts/noto-cjk",
            kind="repo_files",
            phase_introduced=6,
            license="SIL Open Font License 1.1",
            files=(RepoFile(noto_path,
                            config.PRODUCTS_DIR / "atelier" / "wedding" / "fonts" / "NotoSerifCJK-Regular.ttc",
                            approx_bytes=26_411_360, min_bytes=26_411_360,
                            url=f"https://raw.githubusercontent.com/notofonts/noto-cjk/{noto_commit}/{noto_path}",
                            sha256="5d9c31a059600193c9d7968a998bde886ccdc77e934006ad243b41794c496a7d"),),
            notes="From the font's own project on GitHub. Not a model: no graphics memory.",
        )
    )

    return manifest


def models_for_phase(
    phase: int, manifest: list[ModelDownload] | None = None
) -> list[ModelDownload]:
    """The cumulative model set for phases 0..``phase`` (monotonic)."""
    if phase < 0:
        raise ValueError(f"phase must be >= 0, got {phase}")
    manifest = manifest if manifest is not None else build_manifest()
    return [m for m in manifest if m.phase_introduced <= phase]


def build_packs_manifest(hf_home_dir: Path | None = None) -> list[ModelDownload]:
    """The OPTIONAL packs, fetched ONLY with ``--packs``. All are feature-flagged
    OFF in the app, which works fully without them, and all snapshot into the
    shared ``HF_HOME`` cache. Kept OUT of the phase manifest so the normal
    per-phase download set is unchanged; ``--packs`` adds them on top.

    - The Knowledge-Base visual packs (Task 0.13, 01_PROJECT_DESIGN §8.3):
      SigLIP-2 (``KB_SIGLIP_MODEL``) and ColQwen2.5 (``KB_COLQWEN_MODEL``, a
      PEFT adapter, plus the base model its adapter_config names).
    - Higgs Audio v2 emotional narration (``AUDIO_STUDIO_HIGGS_MODEL_ID`` +
      ``AUDIO_STUDIO_HIGGS_TOKENIZER_ID``, 01_PROJECT_DESIGN §5.3).

    Repo ids track ``backend.config`` so a fetch lands where the app loads it.
    """
    hf_home_dir = hf_home_dir or config.HF_HOME_DIR
    return [
        ModelDownload(
            key="siglip",
            title="KB visual pack — SigLIP-2 visual image embeddings (co-resident)",
            repo_id=config.KB_SIGLIP_MODEL,
            kind="hf_snapshot",
            phase_introduced=0,
            license="Apache-2.0 (SigLIP-2)",
            gated=False,
            pack=True,
            hf_home=hf_home_dir,
            sentinels=(
                SnapshotSentinel(
                    names=("model.safetensors", "pytorch_model.bin"),
                    approx_bytes=1_500_000_000,  # ~1.5GB (base checkpoint, fp32)
                    min_bytes=200_000_000,
                ),
            ),
            notes=(
                "OPTIONAL (feature-flagged OFF: OFFLINE_AI_KB_SIGLIP_ENABLED). "
                "Loaded on CPU by transformers from the shared HF cache; gives "
                "images a visual embedding for look-based retrieval."
            ),
        ),
        ModelDownload(
            key="colqwen",
            title="KB visual pack — ColQwen2.5 page-as-image visual-PDF indexing (adapter)",
            repo_id=config.KB_COLQWEN_MODEL,
            kind="hf_snapshot",
            phase_introduced=0,
            license="MIT (ColQwen2.5 adapter; Qwen2.5-VL base terms apply)",
            gated=False,
            pack=True,
            hf_home=hf_home_dir,
            sentinels=(
                SnapshotSentinel(
                    names=("adapter_model.safetensors",),
                    approx_bytes=240_000_000,
                    min_bytes=200_000_000,
                ),
            ),
            notes=(
                "OPTIONAL (feature-flagged OFF: OFFLINE_AI_KB_COLQWEN_ENABLED). "
                "~16GB VRAM; loaded ONLY via the ingestion-time VLM-unload swap. "
                "A PEFT adapter: colpali_engine also loads colqwen_base."
            ),
        ),
        ModelDownload(
            key="colqwen_base",
            title="KB visual pack — ColQwen2.5 base model (vidore/colqwen2.5-base)",
            repo_id="vidore/colqwen2.5-base",
            kind="hf_snapshot",
            phase_introduced=0,
            license="Apache-2.0 (Qwen2.5-VL-3B based)",
            gated=False,
            pack=True,
            hf_home=hf_home_dir,
            sentinels=(
                SnapshotSentinel(names=("model-00001-of-00002.safetensors",),
                                 approx_bytes=5_000_000_000, min_bytes=4_500_000_000),
                SnapshotSentinel(names=("model-00002-of-00002.safetensors",),
                                 approx_bytes=2_510_000_000, min_bytes=2_200_000_000),
            ),
            notes="The base_model_name_or_path in the colqwen adapter's adapter_config.json.",
        ),
        ModelDownload(
            key="higgs",
            title="Audio pack — Higgs Audio v2 emotional narration (3B)",
            repo_id=config.AUDIO_STUDIO_HIGGS_MODEL_ID,
            kind="hf_snapshot",
            phase_introduced=5,
            license="Boson Higgs Audio 2 Community License",
            gated=False,
            pack=True,
            hf_home=hf_home_dir,
            # The whole repo (incl. its demo media): huggingface_hub >= 1.x refuses
            # an offline snapshot_download() of a snapshot that is missing files,
            # and boson_multimodal loads with snapshot_download.
            sentinels=(SnapshotSentinel(names=("model.safetensors",), approx_bytes=11_540_000_000,
                                        min_bytes=11_000_000_000),),
            notes=(
                "OPTIONAL (OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED). ~14GB VRAM, swapped "
                "with XTTS. The repo now redirects to bosonai/higgs-tts-2-3b-base; "
                "the cache keeps the id the app asks for."
            ),
        ),
        ModelDownload(
            key="higgs_tokenizer",
            title="Audio pack — Higgs Audio v2 audio tokenizer",
            repo_id=config.AUDIO_STUDIO_HIGGS_TOKENIZER_ID,
            kind="hf_snapshot",
            phase_introduced=5,
            license="Boson Higgs Audio 2 Community License",
            gated=False,
            pack=True,
            hf_home=hf_home_dir,
            # The whole repo (incl. its demo media): huggingface_hub >= 1.x refuses
            # an offline snapshot_download() of a snapshot that is missing files,
            # and boson_multimodal loads with snapshot_download.
            sentinels=(SnapshotSentinel(names=("model.safetensors",), approx_bytes=806_000_000,
                                        min_bytes=700_000_000),),
        ),
    ]


def validate_repo_id(repo_id: str) -> bool:
    """True if ``repo_id`` is a syntactically valid HF ``owner/name`` id."""
    return bool(_REPO_ID_RE.match(repo_id))


# ---------------------------------------------------------------------------
# Integrity check (pure filesystem — no network; runs in the sandbox)
# ---------------------------------------------------------------------------


def hf_cache_repo_dir(hf_home: Path, repo_id: str) -> Path:
    """The ``models--org--name`` directory inside the HF hub cache."""
    return hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))


def expectations_for(model: ModelDownload) -> list[FileExpectation]:
    """The integrity expectations for one model (concrete paths / globs)."""
    exps: list[FileExpectation] = []
    if model.kind == "gguf_files":
        assert model.dest_dir is not None
        for gf in model.gguf_files:
            exps.append(
                FileExpectation(
                    label=f"{model.key}: {gf.local_name}",
                    approx_bytes=gf.approx_bytes,
                    min_bytes=gf.min_bytes,
                    path=model.dest_dir / gf.local_name,
                )
            )
    elif model.kind == "hf_snapshot":
        assert model.hf_home is not None
        repo_dir = hf_cache_repo_dir(model.hf_home, model.repo_id)
        for sentinel in model.sentinels:
            exps.append(
                FileExpectation(
                    label=f"{model.key}: {model.repo_id} ({' | '.join(sentinel.names)})",
                    approx_bytes=sentinel.approx_bytes,
                    min_bytes=sentinel.min_bytes,
                    glob_root=repo_dir,
                    glob_patterns=tuple(
                        f"snapshots/*/{name}" for name in sentinel.names
                    ),
                )
            )
        if not model.sentinels:
            # Scaffold models with no pinned sentinel yet: verify the snapshot
            # directory merely exists (presence, not size).
            exps.append(
                FileExpectation(
                    label=f"{model.key}: {model.repo_id} (snapshot present)",
                    approx_bytes=0,
                    min_bytes=0,
                    glob_root=repo_dir,
                    glob_patterns=("snapshots/*",),
                )
            )
    elif model.kind == "repo_files":
        for rf in model.files:
            exps.append(
                FileExpectation(
                    label=f"{model.key}: {rf.dest.name}",
                    approx_bytes=rf.approx_bytes,
                    min_bytes=rf.min_bytes,
                    path=rf.dest,
                )
            )
    else:  # pragma: no cover - guarded by the manifest builder
        raise ValueError(f"unknown model kind: {model.kind}")
    return exps


def check_expectations(exps: list[FileExpectation]) -> list[CheckResult]:
    """Stat each expectation and report PASS/FAIL (never raises)."""
    results: list[CheckResult] = []
    for exp in exps:
        resolved = exp.resolve()
        if resolved is None:
            results.append(
                CheckResult(exp.label, False, None, exp.approx_bytes, exp.min_bytes,
                            "missing")
            )
            continue
        size = resolved.stat().st_size
        if size < exp.min_bytes:
            results.append(
                CheckResult(exp.label, False, size, exp.approx_bytes, exp.min_bytes,
                            f"too small ({human(size)} < min {human(exp.min_bytes)})")
            )
        else:
            results.append(
                CheckResult(exp.label, True, size, exp.approx_bytes, exp.min_bytes, "ok")
            )
    return results


def checked_models(models: list[ModelDownload]) -> list[ModelDownload]:
    """The entries an integrity check covers: all but the Phase-2 scaffold
    placeholders, whose real ComfyUI files (fp8 / GGUF) are fetched and checked
    by scripts/download_comfy_models.py instead."""
    return [m for m in models if not m.scaffold]


def run_integrity_check(models: list[ModelDownload]) -> tuple[bool, list[CheckResult]]:
    """Verify every expected file for ``models``. Returns (all_ok, results)."""
    exps: list[FileExpectation] = []
    for model in models:
        exps.extend(expectations_for(model))
    results = check_expectations(exps)
    return (all(r.ok for r in results), results)


# ---------------------------------------------------------------------------
# Human-facing output helpers
# ---------------------------------------------------------------------------


def human(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "?"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024
    return f"{value:.1f}TB"  # pragma: no cover


def format_plan(phase: int, models: list[ModelDownload]) -> str:
    """The --dry-run plan: exactly what a real run would fetch."""
    lines: list[str] = []
    title = PHASE_TITLES.get(phase, f"phase {phase}")
    lines.append(f"Download plan for --phase {phase} ({title}) — "
                 f"{len(models)} model(s):")
    lines.append(f"  models_gguf/  -> {config.MODELS_GGUF_DIR}")
    lines.append(f"  HF_HOME cache -> {config.HF_HOME_DIR}")
    lines.append(f"  {model_store.describe()}")
    lines.append("")
    gated_any = False
    for model in models:
        flags = []
        if model.pack:
            flags.append("optional pack")
        if model.gated:
            flags.append("GATED")
            gated_any = True
        if model.scaffold:
            flags.append("scaffold")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        repo_ok = "ok" if validate_repo_id(model.repo_id) else "INVALID REPO ID"
        lines.append(f"- ({model.key}) {model.title}{flag_str}")
        lines.append(f"    repo: {model.repo_id}  [{repo_ok}]   license: {model.license}")
        lines.append(f"    phase introduced: {model.phase_introduced}")
        if model.kind == "gguf_files":
            assert model.dest_dir is not None
            for gf in model.gguf_files:
                cand = " | ".join(gf.repo_candidates)
                lines.append(
                    f"    file: {gf.local_name}  (~{human(gf.approx_bytes)})"
                    f"  <- {cand}"
                )
                lines.append(f"          -> {model.dest_dir / gf.local_name}")
        elif model.kind == "repo_files":
            for rf in model.files:
                lines.append(f"    file: {rf.repo_path}  (~{human(rf.approx_bytes)})")
                lines.append(f"          -> {rf.dest}")
        else:
            assert model.hf_home is not None
            dest = hf_cache_repo_dir(model.hf_home, model.repo_id)
            lines.append(f"    snapshot -> {dest}")
            for sentinel in model.sentinels:
                lines.append(
                    f"      sentinel: {' | '.join(sentinel.names)} "
                    f"(~{human(sentinel.approx_bytes)})"
                )
        if model.notes:
            lines.append(f"    note: {model.notes}")
        lines.append("")
    total_known = sum(
        gf.approx_bytes
        for m in models
        for gf in m.gguf_files
    ) + sum(
        s.approx_bytes
        for m in models
        for s in m.sentinels
    ) + sum(
        rf.approx_bytes
        for m in models
        for rf in m.files
    )
    lines.append(f"Approx total (known sizes only): ~{human(total_known)} "
                 f"(sizes are approximate — verified for real in Phase 8, DV-025).")
    if gated_any:
        lines.append("")
        lines.append(_gated_help_text())
    return "\n".join(lines)


def _gated_help_text() -> str:
    return (
        "GATED repos in this plan require a ONE-TIME setup on the dev machine:\n"
        "  1. Create a free Hugging Face account and a read token:\n"
        "       https://huggingface.co/settings/tokens\n"
        "  2. Open each GATED model page in a browser and click "
        "'Agree and access repository'\n"
        "     to accept its license (e.g. FLUX.1-dev, FLUX.1-Fill-dev).\n"
        "  3. Log in once so the token is cached for this script:\n"
        "       hf auth login        (or: huggingface-cli login)\n"
        "     or set HF_TOKEN / HUGGING_FACE_HUB_TOKEN in the environment.\n"
        "Without both the accepted license AND a valid token, a gated fetch "
        "fails with 401/403 (GatedRepoError)."
    )


def print_gated_help() -> None:
    print(_gated_help_text())


def format_check(models: list[ModelDownload], results: list[CheckResult]) -> str:
    lines = ["Integrity check:"]
    for r in results:
        mark = "PASS" if r.ok else "FAIL"
        actual = human(r.actual_bytes) if r.actual_bytes is not None else "MISSING"
        lines.append(f"  [{mark}] {r.label}: {actual} (expect ~{human(r.approx_bytes)}, "
                     f"min {human(r.min_bytes)}) — {r.detail}")
    for m in models:
        if m.scaffold:
            lines.append(f"  [SKIP] {m.key}: {m.repo_id} — placeholder, not checked; its "
                         "ComfyUI files are checked by scripts/download_comfy_models.py --check")
    ok = all(r.ok for r in results)
    lines.append("")
    lines.append("RESULT: " + ("all expected files present [OK]"
                               if ok else "MISSING / INCOMPLETE files [FAIL]"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Network side (imports huggingface_hub lazily; only on a real run)
# ---------------------------------------------------------------------------


def enable_network() -> None:
    """Undo the offline switches for this dev-machine downloader ONLY.

    Called immediately before a real fetch — never at import time — so the
    pytest suite and any app import keep the offline state the app set.
    huggingface_hub reads HF_HUB_OFFLINE at *its* import time, so this must
    run before the first `import huggingface_hub` in download_model().
    """
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    # Keep HF_HOME pointed at the shared cache the app will use offline.
    os.environ["HF_HOME"] = str(config.HF_HOME_DIR)


def _require_huggingface_hub():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only on a real run
        raise SystemExit(
            "huggingface_hub is not installed. On the dev machine run\n"
            "    py -m pip install huggingface_hub\n"
            "or preview the plan without it:\n"
            "    python scripts/download_all.py --dry-run"
        ) from exc
    return huggingface_hub


def download_model(model: ModelDownload) -> None:
    """Fetch one model for real. Requires enable_network() to have run."""
    from_urls = bool(model.files) and all(rf.url for rf in model.files)
    hub = None if from_urls else _require_huggingface_hub()
    print(f"\n=== fetching ({model.key}) {model.title} ===")

    if model.kind == "gguf_files":
        assert model.dest_dir is not None
        model.dest_dir.mkdir(parents=True, exist_ok=True)
        for gf in model.gguf_files:
            _download_gguf_file(hub, model.repo_id, gf, model.dest_dir, model.gated)
    elif model.kind == "hf_snapshot":
        assert model.hf_home is not None
        _download_snapshot(hub, model)
    elif model.kind == "repo_files":
        _download_repo_files(hub, model)
    else:  # pragma: no cover
        raise ValueError(f"unknown model kind: {model.kind}")


def _download_gguf_file(hub, repo_id: str, gf: GgufFile, dest_dir: Path, gated: bool) -> None:
    from huggingface_hub.utils import EntryNotFoundError

    target = dest_dir / gf.local_name
    if target.is_file() and target.stat().st_size >= gf.min_bytes:
        print(f"  [skip] {gf.local_name} already present ({human(target.stat().st_size)})")
        return
    # With a model store configured the bytes go there and `target` becomes a
    # symlink to them (scripts/model_store.py); otherwise this is `target`.
    target = model_store.place(target)
    last_err: Exception | None = None
    for candidate in gf.repo_candidates:
        try:
            print(f"  fetching {repo_id}::{candidate} ...")
            fetched = hub.hf_hub_download(
                repo_id=repo_id,
                filename=candidate,
                local_dir=str(target.parent),
            )
            fetched_path = Path(fetched)
            if fetched_path.name != gf.local_name:
                # Normalize to the filename the app expects.
                fetched_path.replace(target)
                print(f"  renamed {fetched_path.name} -> {gf.local_name}")
            print(f"  [ok] {gf.local_name} ({human(target.stat().st_size)})")
            return
        except EntryNotFoundError as exc:
            last_err = exc
            print(f"    (not in repo: {candidate}) — trying next candidate")
        except Exception as exc:  # gated / auth / network
            _maybe_explain_gated(exc, repo_id, gated)
            raise
    raise SystemExit(
        f"none of the candidate filenames for '{gf.local_name}' exist in "
        f"{repo_id}: {', '.join(gf.repo_candidates)}. Verify the published "
        f"names on the model page (Phase 8, DV-026). Last error: {last_err}"
    )


def _download_snapshot(hub, model: ModelDownload) -> None:
    assert model.hf_home is not None
    # The repo's whole models--org--name folder is the unit a model store
    # moves, so the cache's relative snapshot -> blob links keep working.
    model_store.place(hf_cache_repo_dir(model.hf_home, model.repo_id), is_dir=True)
    try:
        print(f"  snapshot_download({model.repo_id}) -> {model.hf_home}/hub ...")
        path = hub.snapshot_download(
            repo_id=model.repo_id,
            cache_dir=str(model.hf_home / "hub"),
            allow_patterns=list(model.allow_patterns) if model.allow_patterns else None,
            ignore_patterns=list(model.ignore_patterns) if model.ignore_patterns else None,
        )
        print(f"  [ok] {model.repo_id} -> {path}")
    except Exception as exc:
        _maybe_explain_gated(exc, model.repo_id, model.gated)
        raise


def _download_repo_files(hub, model: ModelDownload) -> None:
    import shutil

    for rf in model.files:
        if rf.dest.is_file() and rf.dest.stat().st_size >= rf.min_bytes:
            print(f"  [skip] {rf.dest.name} already present ({human(rf.dest.stat().st_size)})")
            continue
        target = model_store.place(rf.dest)
        staging = model_store.staging_dir(target.parent / f".download-{model.key}")
        try:
            print(f"  fetching {model.repo_id}::{rf.repo_path} -> {rf.dest}")
            if rf.url:
                fetched = _download_url(rf, staging)
            else:
                fetched = hub.hf_hub_download(repo_id=model.repo_id, filename=rf.repo_path,
                                              local_dir=str(staging))
        except Exception as exc:
            _maybe_explain_gated(exc, model.repo_id, model.gated)
            raise
        shutil.move(fetched, target)
        shutil.rmtree(staging, ignore_errors=True)
        print(f"  [ok] {rf.dest.name} ({human(target.stat().st_size)})")


def _download_url(rf: RepoFile, staging: Path) -> Path:
    """Fetch ``rf.url`` into ``staging``. Stops when the bytes aren't the expected ones."""
    import hashlib
    import shutil
    import urllib.request

    staging.mkdir(parents=True, exist_ok=True)
    path = staging / rf.dest.name
    with urllib.request.urlopen(rf.url, timeout=60) as resp, open(path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    with open(path, "rb") as done:
        found = hashlib.file_digest(done, "sha256").hexdigest()
    if rf.sha256 and found != rf.sha256:
        path.unlink()
        raise SystemExit(f"{rf.url} isn't the expected file (sha256 {found}, expected {rf.sha256}). "
                         "Nothing was installed.")
    return path


def _maybe_explain_gated(exc: Exception, repo_id: str, gated: bool) -> None:
    name = type(exc).__name__
    text = f"{name}: {exc}"
    if gated or "Gated" in name or "401" in text or "403" in text:
        print(f"\n  !! access denied fetching {repo_id} ({name}).")
        print("  This repo is GATED — you must accept its license AND be logged in.")
        print_gated_help()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download OFFLINE AI model weights into the shared caches "
                    "(dev machine). Through Phase 1: Qwen2.5-VL-7B GGUF + "
                    "bge-m3 + faster-whisper-large-v3.",
    )
    parser.add_argument(
        "--phase", type=int, default=1,
        help="download the cumulative model set through phase N (default: 1)",
    )
    parser.add_argument(
        "--packs", action="store_true",
        help="also fetch the OPTIONAL packs: the Knowledge-Base visual packs "
             "(SigLIP-2, ColQwen2.5 + its base, Task 0.13) and Higgs Audio v2 "
             "emotional narration (+ its tokenizer); all are feature-flagged OFF "
             "in the app, which works without them",
    )
    parser.add_argument(
        "--dry-run", "--list", dest="dry_run", action="store_true",
        help="print the plan and validate repo ids syntactically; no network, "
             "no huggingface_hub import (sandbox-safe)",
    )
    parser.add_argument(
        "--check-only", dest="check_only", action="store_true",
        help="run only the on-disk integrity check for the selected phase",
    )
    parser.add_argument(
        "--only", metavar="KEY", action="append", default=None,
        help="restrict to one or more model keys (e.g. --only vlm --only stt)",
    )
    parser.add_argument(
        "--models-dir", type=Path, default=None,
        help="override the GGUF target dir (default: config.MODELS_GGUF_DIR)",
    )
    parser.add_argument(
        "--hf-home", type=Path, default=None,
        help="override the shared HF cache dir (default: config.HF_HOME_DIR)",
    )
    return parser


def select_models(args: argparse.Namespace) -> list[ModelDownload]:
    manifest = build_manifest(models_gguf_dir=args.models_dir, hf_home_dir=args.hf_home)
    models = models_for_phase(args.phase, manifest)
    # --packs adds the OPTIONAL visual packs on top of the phase set (Task 0.13).
    if getattr(args, "packs", False):
        models = models + build_packs_manifest(hf_home_dir=args.hf_home)
    if args.only:
        available = list(models)
        wanted = set(args.only)
        models = [m for m in models if m.key in wanted]
        missing = wanted - {m.key for m in models}
        if missing:
            hint = "--phase %d%s" % (args.phase, " --packs" if getattr(args, "packs", False) else "")
            raise SystemExit(
                f"unknown/out-of-phase model key(s): {', '.join(sorted(missing))}. "
                f"Available at {hint}: {', '.join(m.key for m in available)}"
            )
    return models


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = select_models(args)

    if not models:
        print(f"No models registered for --phase {args.phase}.")
        return 0

    # Dry-run: preview only. Deliberately does NOT import huggingface_hub or
    # touch the network — this is the sandbox-safe path (§5).
    if args.dry_run:
        print(format_plan(args.phase, models))
        # Also surface the current on-disk status so a dry-run doubles as a
        # "what's left to fetch" report.
        ok, results = run_integrity_check(checked_models(models))
        print()
        print(format_check(models, results))
        return 0

    # Check-only: integrity check against the filesystem, no network.
    if args.check_only:
        ok, results = run_integrity_check(checked_models(models))
        print(format_check(models, results))
        return 0 if ok else 1

    # Real run — this is the only path that enables the network.
    print(f"Downloading the model set through --phase {args.phase} "
          f"({PHASE_TITLES.get(args.phase, 'phase ' + str(args.phase))}).")
    if any(m.gated for m in models):
        print()
        print_gated_help()
    enable_network()
    print(model_store.describe())
    for model in models:
        if model.scaffold:
            # The Phase-2 Flux placeholders: the real ComfyUI files (fp8 / GGUF
            # conversions) come from scripts/download_comfy_models.py; fetching
            # these whole bf16 repos would only waste ~50GB.
            print(f"\n=== skipping ({model.key}) {model.title}: scaffold entry -- "
                  "use scripts/download_comfy_models.py ===")
            continue
        download_model(model)

    print("\nAll fetches attempted — verifying on-disk integrity ...\n")
    ok, results = run_integrity_check(checked_models(models))
    print(format_check(models, results))
    if not ok:
        print("\nSome files are missing or incomplete. Re-run to resume "
              "(completed files are skipped), and check gated-repo access.")
        return 1
    print("\nDone. For a machine without a network, copy models_gguf/ and hf_home/ "
          "there (docs/INSTALL_LINUX.md §1).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
