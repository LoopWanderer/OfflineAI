"""subject_infer.py -- the Custom-Subject INFERENCE half (Task 2.8).

`01_PROJECT_DESIGN.md` §4.2b row "Custom Subject -- inference" (Flux.1-dev
**fp8** + a trained/uploaded `.safetensors` LoRA) and §4.4's journey ("...or
upload a LoRA and generate"). A deliberately small delta on Task 2.3's
Generate T2I plumbing (`backend/products/image_studio/service.py`'s
`generate()` / `_generate_params()`): the SAME fp8 base + recipe shape, with
one addition -- a `LoraLoaderModelOnly` node whose `lora_name` +
`strength_model` are injected from the request.

What this module owns:

1. **LoRA resolution** -- `resolve_lora()` maps an optional `lora_id` onto a
   `LoraRef` naming the file `LoraLoaderModelOnly` will load (or `None` for a
   plain T2I render with no LoRA attached). It reuses Task 2.7's shared store
   (`subject_train.lora_path` / `lora_sidecar`) -- a trained LoRA and an
   uploaded one are indistinguishable once they're in the store.
2. **The upload slot** -- `publish_uploaded_lora()` validates an externally
   supplied `.safetensors` (a real, engine-independent structural check: the
   safetensors header parses and names at least one real tensor -- no GPU or
   model weights needed to verify this) and writes it into the SAME shared
   store Task 2.7's trainer publishes to, with a sidecar in the same shape, so
   it lists/downloads/selects exactly like a trained LoRA -- no separate code
   path for "uploaded" vs. "trained" beyond how the file arrived.
3. **The recipe plan** -- `build_plan()` is a pure function (mirrors
   `service._generate_params`): with a LoRA it targets `workflows/
   subject_infer.json` (Generate T2I + the LoRA loader node) and injects
   `lora_name` + `strength_model`; with none it targets the EXACT SAME
   `workflows/generate_t2i.json` Task 2.3 already runs -- no dummy LoRA node
   ever reaches ComfyUI when the user didn't pick one.

No separate Model-Manager row for the LoRA: like Try-On's CatVTON LoRA, it
attaches inside the workflow graph, so acquiring the fp8 base
(`config.IMAGE_STUDIO_GEN_PRIMARY_KEY`, shared with Generate) is the only
load -- the meter never shows more than the ~11GB fp8 footprint plus the
small LoRA tensor.

`known_model_files()` (`backend/comfy_driver.py`) only lists filenames the
offline bundle SHIPS -- a trained-or-uploaded LoRA is legitimately outside
that manifest (it's user/runtime state, not part of the download bundle), so
callers pass the resolved LoRA's filename via `run_workflow`'s
`extra_known_models=` rather than weakening strict validation for every other
loader in the recipe.

Sandbox seam: none of this needs one. Resolving a LoRA is a filesystem lookup,
the safetensors sniff is pure struct/json parsing (the exact format
`scripts/mock_fluxgym.write_minimal_safetensors` already produces), and
`build_plan` only shapes a dict -- the ComfyUI engine touchpoint is entirely
`comfy_driver.run_workflow`'s (Task 2.1's mock).
"""

from __future__ import annotations

import io
import json
import logging
import os
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

from backend import uploads
from backend.products.image_studio import subject_train

log = logging.getLogger("offline_ai.image_studio.subject_infer")

WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"
T2I_WORKFLOW = WORKFLOWS_DIR / "generate_t2i.json"
LORA_WORKFLOW = WORKFLOWS_DIR / "subject_infer.json"

# The LoRA loader node's title in subject_infer.json (comfy_driver addresses
# nodes by title -- see workflows/README.md's "Custom Subject inference" table).
LORA_NODE_TITLE = "title:Load Subject LoRA"


class SubjectInferError(RuntimeError):
    """Base class for subject-infer orchestration failures."""


class InvalidLoraFileError(SubjectInferError):
    """An uploaded file is not a plausible Flux LoRA `.safetensors`."""


class LoraTooLargeError(SubjectInferError):
    """An uploaded LoRA exceeds the configured size cap."""


# ---------------------------------------------------------------------------
# LoRA resolution (the shared store, Task 2.7) -- None means "no LoRA"
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraRef:
    """A resolved LoRA. `filename` is what `LoraLoaderModelOnly` loads --
    resolved via the store's `extra_model_paths.yaml` mapping in real mode
    (`docs/FLUXGYM_SETUP.md` §5); `trigger_word` (if the sidecar has one) is
    what the UI pre-inserts into the prompt box."""

    id: str
    filename: str
    trigger_word: Optional[str]
    label: Optional[str] = None


def resolve_lora(lora_id: Optional[str]) -> Optional[LoraRef]:
    """`None` if no LoRA was requested -- a plain T2I render, identical to
    Generate's t2i sub-mode. Otherwise the resolved store entry. Raises
    `subject_train.UnknownLoraError` (a `KeyError`) for an id that isn't in
    the store -- the service surfaces that as a 404, same as the download
    endpoint does for the same error."""
    if lora_id is None or not lora_id.strip():
        return None
    clean_id = lora_id.strip()
    path = subject_train.lora_path(clean_id)  # raises UnknownLoraError if absent
    sidecar = subject_train.lora_sidecar(clean_id)
    return LoraRef(
        id=clean_id,
        filename=path.name,
        trigger_word=sidecar.get("trigger_word"),
        label=sidecar.get("label"),
    )


# ---------------------------------------------------------------------------
# The upload slot -- validate + publish into the SAME shared store
# ---------------------------------------------------------------------------


# The format's own limit on its header (what `safetensors` itself refuses above).
_MAX_HEADER_BYTES = 100_000_000
_publish_lock = threading.Lock()  # two uploads must not pick the same id


def _looks_like_safetensors(stream: BinaryIO) -> bool:
    """Real, engine-independent structural validation: a safetensors file is
    an 8-byte little-endian header LENGTH, then that many bytes of a JSON
    object mapping tensor names -> `{dtype, shape, data_offsets}` (plus an
    optional `__metadata__` entry, which does not itself count as a tensor).
    This is the exact shape `scripts/mock_fluxgym.write_minimal_safetensors`
    writes -- no torch/safetensors dependency needed to check it, and no
    mock is needed either: this runs for real in the sandbox."""
    size = stream.seek(0, io.SEEK_END)
    if size < 8:
        return False
    stream.seek(0)
    (header_len,) = struct.unpack("<Q", stream.read(8))
    if not 0 < header_len <= min(size - 8, _MAX_HEADER_BYTES):
        return False
    try:
        header = json.loads(stream.read(header_len).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(header, dict) or not header:
        return False
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        return False
    return all(
        isinstance(entry, dict) and {"dtype", "shape", "data_offsets"} <= set(entry)
        for entry in tensors.values()
    )


def _unique_lora_id(base: str) -> str:
    """`base` (already slugified) disambiguated against the live store so an
    upload never collides with an existing trained-or-uploaded LoRA."""
    store = subject_train.loras_dir()
    candidate = base
    while os.path.lexists(store / f"{candidate}.safetensors"):  # a dangling symlink counts
        candidate = f"{base}-{uuid.uuid4().hex[:6]}"
    return candidate


def publish_uploaded_lora(
    source: Union[bytes, BinaryIO],
    *,
    filename: str,
    max_bytes: int,
    label: Optional[str] = None,
    trigger_word: Optional[str] = None,
    kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate + store an externally-supplied Flux LoRA into the SAME shared
    store Task 2.7's trainer publishes to (§4.4 "...or upload a LoRA and
    generate") -- it lands with a sidecar in the same shape `list_loras()`
    already reads, so it appears in `GET /subject/loras`, the Infer picker,
    and the download endpoint with no changes to any of them. Returns the
    entry dict in the same shape `subject_train.list_loras()` yields.

    Raises `InvalidLoraFileError` (bad extension / unparseable header) or
    `LoraTooLargeError` (over `max_bytes`) -- both are the caller's cue to
    surface a 422/413, never a partial write.

    `source` is the file's bytes or an open, seekable file. A file is checked by
    its size and its header, then copied in pieces, so it is never whole in memory
    (KI-048). Blocking: call it in a worker thread."""
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    size = stream.seek(0, io.SEEK_END)
    clean_name = (filename or "").strip() or "upload.safetensors"
    if not clean_name.lower().endswith(".safetensors"):
        raise InvalidLoraFileError(
            f"'{clean_name}' is not a .safetensors file -- Flux LoRAs must be "
            f"in safetensors format"
        )
    if not size:
        raise InvalidLoraFileError(f"'{clean_name}' is empty")
    if size > max_bytes:
        raise LoraTooLargeError(uploads.too_large(max_bytes, clean_name))
    if not _looks_like_safetensors(stream):
        raise InvalidLoraFileError(
            f"'{clean_name}' does not look like a valid safetensors file "
            f"(missing/malformed tensor header)"
        )

    stem = Path(clean_name).stem
    display_label = (label or "").strip() or stem
    clean_trigger = (trigger_word or "").strip() or None
    store = subject_train.loras_dir()
    store.mkdir(parents=True, exist_ok=True)
    stream.seek(0)
    # Not a .safetensors until it is complete, so the picker never lists half a file.
    part = store / f".upload-{uuid.uuid4().hex}.part"
    uploads.save_stream(stream, part)
    try:
        with _publish_lock:
            lora_id = _unique_lora_id(subject_train.slugify(display_label))
            target = store / f"{lora_id}.safetensors"
            part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    sidecar = {
        "id": lora_id,
        "label": display_label,
        "trigger_word": clean_trigger,
        "kind": kind,
        "source": "uploaded",
        "original_filename": clean_name,
        "uploaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (store / f"{lora_id}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    log.info(
        "subject_infer: stored uploaded LoRA '%s' (from '%s', %d bytes)",
        lora_id, clean_name, size,
    )
    return {
        "id": lora_id,
        "label": display_label,
        "trigger_word": clean_trigger,
        "kind": kind,
        "filename": target.name,
        "size_bytes": target.stat().st_size,
    }


# ---------------------------------------------------------------------------
# The recipe plan (pure -- mirrors service._generate_params)
# ---------------------------------------------------------------------------


@dataclass
class InferPlan:
    """The validated request, ready for `comfy_driver.run_workflow`.
    `extra_known_models` is `[lora.filename]` when a LoRA is attached (so
    mock-mode strict validation doesn't reject the dynamic filename) or empty
    for the plain-T2I path."""

    workflow_path: Path
    params: Dict[str, dict]
    lora: Optional[LoraRef]
    extra_known_models: list = field(default_factory=list)


def build_plan(
    *,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
    batch: int,
    strength: float,
    lora: Optional[LoraRef],
) -> InferPlan:
    """The Generate T2I params (title-addressed, identical to
    `service._generate_params`'s t2i branch) plus -- only when `lora` is set
    -- the LoRA loader's `lora_name` + `strength_model`. With no LoRA this
    targets the EXACT SAME `generate_t2i.json` Task 2.3 runs; nothing new
    reaches ComfyUI for a plain render."""
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": guidance},
        "title:Sampler": {"seed": seed, "steps": steps, "denoise": 1.0},
        "title:Empty Latent": {"width": width, "height": height, "batch_size": batch},
    }
    if lora is None:
        return InferPlan(workflow_path=T2I_WORKFLOW, params=params, lora=None)
    params[LORA_NODE_TITLE] = {"lora_name": lora.filename, "strength_model": strength}
    return InferPlan(
        workflow_path=LORA_WORKFLOW,
        params=params,
        lora=lora,
        extra_known_models=[lora.filename],
    )
