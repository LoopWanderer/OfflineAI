"""comfy_driver.py -- the shared ComfyUI API-mode engine wrapper (Task 2.1).

ComfyUI is the project's single image/video engine (`01_PROJECT_DESIGN.md`
"Backend -> Image/video engine: ComfyUI in API mode" and §4.3). Every Flux
image job (Phase 2: Generate / Edit / Try-On / Custom-Subject / Face-swap /
Virtual Staging) and Video Studio's face swap and upscale (Phase 7) run
through this one wrapper by submitting a saved **API-format workflow JSON "recipe"** with
parameters injected, then collecting the output images. Later phases only add
recipes -- the plumbing lives here.

Five pieces the task asks for:

1. **ComfyUIManager** -- owns the `engines/comfyui/` portable headless
   subprocess (`--listen 127.0.0.1 --port <config>` + offline/no-update
   flags), waits for `/system_stats` readiness, and stops cleanly. It
   satisfies `model_manager.ComfyUIBackend` (load / free_memory / is_running)
   so the Model Manager's lazy-load, idle-unload, and Release VRAM drive it:
   "release" = POST ComfyUI's `/free` API (unload models + soft cache clear);
   a **full stop** kills the process (app shutdown, `comfy_driver.shutdown()`).
   A ComfyUI the app did not start that already answers on the port is used
   as is and left running at shutdown (KI-114).

2. **run_workflow(workflow, params) -> images** -- load an API-format
   workflow JSON from a product's `workflows/` folder, inject parameters
   (prompt text, seeds, input-image names, LoRA names, denoise, sizes) by
   addressing node **ids or `_meta.title`s**, submit via `/prompt`, track
   execution over the **WebSocket** for progress callbacks, and fetch the
   resulting images over `/view`.

3. **upload_image(path)** -- POST an input image to ComfyUI's `/upload/image`
   so a LoadImage node can reference it by name. The app deletes its own
   files from ComfyUI's input/ and output/ folders: each run's uploads and
   results right after the run, and any leftovers on start, stop and session
   wipe (KI-003; see "The app's own files in ComfyUI's folders" below).

4. **Robust error surfacing** -- node errors and OOM propagate as READABLE
   typed exceptions; OOM raises `ComfyOutOfMemoryError`, and
   `run_workflow_with_fallback()` is the documented hook the caller uses to
   retry with a lighter workflow variant (design doc §4.3: fp8 edge -> Q5_K_S
   on OOM).

5. **An async progress interface the frontend can poll per job** -- a
   thread-safe `ComfyJob` in a `ProgressRegistry`, updated as WebSocket events
   arrive, exposed at `GET /api/comfy/job/{id}` (this module's `router`).
   `submit_workflow_job()` runs a workflow in a worker thread and returns the
   pollable job (the pattern Phase-2 product endpoints use).

Required custom nodes + how to install them into the offline portable are
documented in `docs/COMFYUI_CUSTOM_NODES.md` (ComfyUI-GGUF + a MultiGPU/
DisTorch T5->RAM offload node, controlnet_aux, x-flux-comfyui,
MistoControlNet-Flux-dev, ReActor).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): there is NO GPU, no
ComfyUI binary, and no model weights in the sandbox. `component_mode("comfy")`
selects the implementation. In mock mode `MockComfyClient` runs for real: it
**validates the workflow JSON** (parses, every injection target node id/title
resolves, referenced model filenames exist in the manifest), **simulates
progress events**, and returns **Pillow placeholder PNGs** labelled with the
workflow name + injected params -- so every line of plumbing (injection,
progress, job polling, the OOM->fallback path, uploads) is exercised end to
end without hardware. The real HTTP+WebSocket path is written now and first
exercised in Phase 8 (`docs/DEFERRED_VERIFICATION.md`); the launch flags and
WebSocket wiring are blind-authored from ComfyUI docs per §5.

Windows/offline: paths use pathlib (OS-agnostic); model files are never
downloaded here; `httpx` is the HTTP client (already a project dep) and the
real WebSocket uses `websocket-client` (imported lazily -- only the real path
needs it, so the sandbox never imports it).
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import httpx

from backend import config, job_context, session
from backend.config import ModelSpec
from backend.model_manager import BackendStopTimeout

log = logging.getLogger("offline_ai.comfy_driver")

# How long a graceful ComfyUI stop may take before a hard kill (the app
# shutdown / Release-VRAM full-stop must never hang on a wedged process).
GRACEFUL_STOP_TIMEOUT_S: float = 10.0

# Sandbox-only OOM / node-error triggers a workflow can carry so the mock
# raises the typed exception deterministically (see MockComfyClient). A node
# whose class_type is one of these (or whose _meta.title matches) forces the
# mock to fail -- used by the OOM->fallback demo/tests. The REAL ComfyUI would
# reject these unknown node types, so they only ever appear in mock fixtures.
MOCK_OOM_SENTINEL = "MockOutOfMemory"
MOCK_OOM_TITLE = "__MOCK_OOM__"
MOCK_NODE_ERROR_SENTINEL = "MockNodeError"
MOCK_NODE_ERROR_TITLE = "__MOCK_NODE_ERROR__"


def add_mock_oom_sentinel(
    workflow: Dict[str, dict], *, node_id: str = "__mock_oom__"
) -> Dict[str, dict]:
    """Append the OOM sentinel node so `MockComfyClient` raises a
    `ComfyOutOfMemoryError` on this workflow -- the sandbox seam callers use to
    exercise the fp8->Q5_K_S fallback for real without hardware. The node
    SHAPE stays owned here (not hand-built by callers), so a future change to
    how the mock recognises the sentinel only touches this module. Mutates and
    returns `workflow`. Add it ONLY in mock mode -- the REAL ComfyUI rejects the
    unknown node type."""
    workflow[node_id] = {
        "class_type": MOCK_OOM_SENTINEL,
        "inputs": {},
        "_meta": {"title": MOCK_OOM_TITLE},
    }
    return workflow


# =============================================================================
# Errors -- everything surfaces as a readable, typed exception (task item 4)
# =============================================================================


class ComfyError(RuntimeError):
    """Base class for everything raised by this module."""


class ComfyFilesMissingError(ComfyError, FileNotFoundError):
    """The ComfyUI portable, its interpreter, or an input file is absent.
    Never triggers a download (the production machine may be offline)."""


class ComfyServerStartupError(ComfyError):
    """ComfyUI exited or failed to become ready within the timeout."""


class ComfyNotRunningError(ComfyError):
    """A request was made but ComfyUI is not reachable -- the caller skipped
    the Model Manager lazy-load (`manager.acquire(product, ['image_*'])`)."""


class ComfyWorkflowError(ComfyError, ValueError):
    """The workflow JSON is malformed, an injection target does not resolve,
    or a referenced model file is not in the offline bundle manifest."""


class ComfyPromptRejectedError(ComfyWorkflowError):
    """ComfyUI's `/prompt` refused the workflow at validation time
    (`node_errors`) -- e.g. a missing input link or an unknown node."""

    def __init__(self, message: str, node_errors: Optional[dict] = None) -> None:
        super().__init__(message)
        self.node_errors = node_errors or {}


class ComfyExecutionError(ComfyError):
    """A node raised during execution. Carries the offending node id/type and
    ComfyUI's exception details so the failure is readable, not a bare 500."""

    def __init__(
        self,
        message: str,
        *,
        node_id: Optional[str] = None,
        node_type: Optional[str] = None,
        exception_type: Optional[str] = None,
        exception_message: Optional[str] = None,
        traceback: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.node_type = node_type
        self.exception_type = exception_type
        self.exception_message = exception_message
        self.traceback = list(traceback) if traceback else []


class ComfyOutOfMemoryError(ComfyExecutionError):
    """A CUDA/HIP out-of-memory during execution. The typed signal the caller
    catches to retry with a lighter workflow variant (see
    `run_workflow_with_fallback` and design doc §4.3 fp8 edge -> Q5_K_S)."""


# KI-112: an out-of-memory that ComfyUI catches itself can reach us as a device
# mismatch instead. ComfyUI 0.47's `VAE.encode` (reached through a ControlNet's
# hint encode) catches its own OOM, partly unloads the models and retries tiled;
# that retry can run with the VAE weights still on the CPU and fail with
# "Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the
# same" (seen in the DV-145 run B, 2026-12-10). Counting that one message as an
# OOM lets the caller free VRAM and retry on the lighter model. Kept narrow: only
# a CUDA input meeting CPU weights, in the current and the older torch wording.
# A genuine device bug then costs one pointless retry and fails with the same text.
_OOM_DEVICE_MISMATCH_RE = re.compile(
    r"input type \((?:cuda\w*|torch\.cuda\.\w+)\) and "
    r"weight type \((?:cpu\w*|torch\.\w+)\) should be the same"
)


class ComfyTimeoutError(ComfyError):
    """Execution did not finish within the execution timeout."""


# The plain messages a stalled prompt fails its job with (KI-160, the owner's
# decision J): which one depends on what could be done about ComfyUI.
STALL_MSG_RESTARTED = ("The image engine stopped responding. It has been restarted; "
                       "please try again.")
STALL_MSG_OUTSIDE = ("The image engine stopped responding. It was started outside this "
                     "app, so it needs a restart: restart ComfyUI, then try again.")
STALL_MSG_RESTART_FAILED = ("The image engine stopped responding, and restarting it "
                            "failed. Restart the app, then try again.")


# A result ComfyUI names but no longer has (KI-243: its memory of a deleted file).
RESULT_GONE_MSG = ("The image engine finished, but its picture is no longer there. "
                   "Please try again.")


class ComfyStalledError(ComfyError):
    """KI-160: the prompt sat in ComfyUI's queue with nothing running and no
    progress for `config.COMFY_STALL_S` seconds -- a dead prompt worker or a
    stuck queue. Raised by the wait with `detail` for the log; `run_workflow`
    then restarts the app's own ComfyUI (never an outside one) and sets the
    plain message the job fails with. The job is never retried."""

    def __init__(self, detail: str, *, prompt_id: str = "", waited_s: float = 0.0) -> None:
        super().__init__(STALL_MSG_OUTSIDE)
        self.detail = detail
        self.prompt_id = prompt_id
        self.waited_s = waited_s
        self.restarted: Optional[bool] = None

    def set_outcome(self, message: str, restarted: Optional[bool]) -> None:
        self.args = (message,)
        self.restarted = restarted


# =============================================================================
# Workflow loading + parameter injection (address nodes by id or title)
# =============================================================================
# The class_type -> filename-input-field(s) map for the loader nodes whose
# model files we validate against the offline-bundle manifest. Extend as new
# recipe loaders appear (blind-authored per §5; reconciled in Phase 8).
_LOADER_FILENAME_FIELDS: Dict[str, Tuple[str, ...]] = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "CheckpointLoader": ("ckpt_name",),
    "UNETLoader": ("unet_name",),
    "UnetLoaderGGUF": ("unet_name",),
    "UnetLoaderGGUFAdvanced": ("unet_name",),
    "VAELoader": ("vae_name",),
    "CLIPLoader": ("clip_name",),
    "CLIPLoaderGGUF": ("clip_name",),
    "DualCLIPLoader": ("clip_name1", "clip_name2"),
    "DualCLIPLoaderGGUF": ("clip_name1", "clip_name2"),
    "ControlNetLoader": ("control_net_name",),
    "LoraLoader": ("lora_name",),
    "LoraLoaderModelOnly": ("lora_name",),
    "CLIPVisionLoader": ("clip_name",),
    "UpscaleModelLoader": ("model_name",),
    "IPAdapterModelLoader": ("ipadapter_file",),
    # XLabs Flux IP-Adapter loader (x-flux-comfyui). Note the upstream widget
    # typo "ipadatper"; it also names the CLIP-Vision file it loads itself.
    "LoadFluxIPAdapter": ("ipadatper", "clip_vision"),
    "StyleModelLoader": ("style_model_name",),
    # Base-independent Edit toolkit (Task 2.4) -- BiRefNet bg removal + GFPGAN
    # face restore. These name their model file on a widget the driver validates
    # against the manifest just like every other loader. `ReActorRestoreFace`
    # (ComfyUI-ReActor, docs/COMFYUI_CUSTOM_NODES.md #5) carries the GFPGAN model
    # name directly on the node; `LoadRembgByBiRefNetModel` (the BiRefNet node,
    # #7) is the classic loader/apply split. Blind-authored per §5; the exact
    # class/widget names are a Phase-8 reconciliation row (docs/DEFERRED_*.md).
    "LoadRembgByBiRefNetModel": ("model",),
    "ReActorRestoreFace": ("model",),
    # Face swap (Task 2.9). ReActor's `ReActorFaceSwap`
    # (ComfyUI-ReActor, docs/COMFYUI_CUSTOM_NODES.md #5) names its InSwapper ONNX
    # model on the `swap_model` widget -- validated against the manifest. Its
    # `face_restore_model` widget is deliberately NOT listed here: it carries the
    # sentinel string "none" when the optional GFPGAN pass is off (the restore is a
    # separate chained `ReActorRestoreFace` node above), and "none" is not a bundle
    # file. Blind-authored per §5; the exact class/widget names are a Phase-8
    # reconciliation row.
    "ReActorFaceSwap": ("swap_model",),
    # Try-on automatic mask/densepose prep (Task 2.6, tryon_mask.json). The
    # CatVTON automasker bundles SCHP human-parsing + DensePose and names both
    # model files on the node; it builds the agnostic clothing mask by cloth_type.
    # Blind-authored class/widget names (docs/COMFYUI_CUSTOM_NODES.md / catvton-flux)
    # -- reconciled in Phase 8 (docs/DEFERRED_VERIFICATION.md).
    "CatVTONAutoMasker": ("densepose_ckpt", "schp_ckpt"),
    # ComfyUI-MultiGPU / GGUF-DisTorch loader variants (docs/COMFYUI_CUSTOM_NODES.md
    # row 1b) -- the device-override loaders that offload the T5 text encoder to
    # system RAM ("T5 always offloaded to system RAM", §4.3). Same filename
    # widgets as their non-MultiGPU siblings, so validation still resolves the
    # model files against the manifest (Task 2.3's generate recipes use the
    # DualCLIP variant; the Unet variants land with Phase-3 staging).
    "UnetLoaderGGUFMultiGPU": ("unet_name",),
    "UnetLoaderGGUFDisTorchMultiGPU": ("unet_name",),
    "UnetLoaderGGUFAdvancedDisTorchMultiGPU": ("unet_name",),
    "CLIPLoaderGGUFMultiGPU": ("clip_name",),
    "DualCLIPLoaderMultiGPU": ("clip_name1", "clip_name2"),
    "DualCLIPLoaderGGUFMultiGPU": ("clip_name1", "clip_name2"),
}


@dataclass(frozen=True)
class ModelRef:
    node_id: str
    class_type: str
    field: str
    filename: str


@dataclass
class ValidationReport:
    node_count: int
    model_refs: List[ModelRef]
    unknown_models: List[ModelRef]


def known_model_files(extra: Optional[Sequence[str]] = None) -> FrozenSet[str]:
    """Every model filename the offline bundle ships: the MODEL_TABLE base
    files ∪ `config.COMFY_AUX_MODEL_FILES` (T5/CLIP/VAE + the ControlNet/
    IP-Adapter/LoRA/edit toolkit) ∪ `extra` (caller-supplied, for filenames
    that are legitimately dynamic rather than shipped in the bundle -- e.g. a
    Custom-Subject LoRA trained by Task 2.7 or uploaded by Task 2.8: its
    presence is verified independently, on disk, by the caller, so it isn't
    (and can't be) enumerated in the static manifest). A workflow loader
    referencing anything outside this combined set is flagged (sandbox-strict)
    or warned (real)."""
    files: set[str] = set()
    for spec in config.MODEL_TABLE.values():
        files.update(spec.files)
    files.update(config.COMFY_AUX_MODEL_FILES)
    if extra:
        files.update(extra)
    return frozenset(files)


def _looks_like_api_workflow(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and bool(obj)
        and all(isinstance(v, dict) and "class_type" in v for v in obj.values())
    )


def _as_api_workflow(raw: Any, *, source: str) -> Dict[str, dict]:
    """Coerce/validate a parsed JSON blob into an API-format prompt dict
    (`{node_id: {class_type, inputs, _meta}}`). Accepts a `{"prompt": {...}}`
    wrapper; rejects the UI-graph export with a pointer to 'Save (API
    Format)'."""
    if (
        isinstance(raw, dict)
        and "prompt" in raw
        and _looks_like_api_workflow(raw["prompt"])
    ):
        raw = raw["prompt"]
    if isinstance(raw, dict) and "nodes" in raw and "links" in raw:
        raise ComfyWorkflowError(
            f"{source}: this is a UI-GRAPH ComfyUI workflow, not the API "
            f"format the driver needs. In ComfyUI enable dev mode "
            f"(Settings -> 'Enable Dev mode Options') and use "
            f"'Save (API Format)'."
        )
    if not isinstance(raw, dict) or not raw:
        raise ComfyWorkflowError(
            f"{source}: not an API-format ComfyUI workflow (expected a JSON "
            f"object mapping node ids to node objects)."
        )
    for node_id, node in raw.items():
        if not isinstance(node, dict) or "class_type" not in node:
            raise ComfyWorkflowError(
                f"{source}: node '{node_id}' is missing 'class_type' -- not a "
                f"valid API-format node."
            )
        if "inputs" in node and not isinstance(node["inputs"], dict):
            raise ComfyWorkflowError(
                f"{source}: node '{node_id}' has a non-object 'inputs'."
            )
    return raw


def load_workflow(path: Union[str, os.PathLike]) -> Dict[str, dict]:
    """Load + validate an API-format workflow JSON from disk (a product's
    `workflows/` folder). Raises `ComfyWorkflowError` on a missing file, a
    JSON parse error, or a non-API-format document."""
    p = Path(path)
    if not p.is_file():
        raise ComfyWorkflowError(
            f"workflow file not found: {p}. API-format workflow JSON recipes "
            f"live in a product's workflows/ folder (e.g. "
            f"backend/products/image_studio/workflows/)."
        )
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComfyWorkflowError(f"workflow {p} is not valid JSON: {exc}") from exc
    return _as_api_workflow(raw, source=str(p))


def _titles(workflow: Dict[str, dict]) -> List[str]:
    return sorted(
        {
            str(node.get("_meta", {}).get("title"))
            for node in workflow.values()
            if isinstance(node, dict) and node.get("_meta", {}).get("title")
        }
    )


def resolve_node(workflow: Dict[str, dict], selector: Union[str, int]) -> str:
    """Resolve a node SELECTOR to a node id. A selector is one of:

    - a raw node id (`"6"`) or `"#6"`;
    - `"title:<title>"` -- match `_meta.title` (must be unique);
    - `"class:<class_type>"` -- match `class_type` (must be unique);
    - a bare string tried as an id first, then as a title.

    Raises `ComfyWorkflowError` naming the available ids/titles when the
    selector does not resolve, or when a title/class is ambiguous.
    """
    s = str(selector)

    def _unique(matches: List[str], what: str, value: str) -> str:
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ComfyWorkflowError(
                f"no node with {what} {value!r}. Available ids: "
                f"{sorted(workflow)}; titles: {_titles(workflow)}."
            )
        raise ComfyWorkflowError(
            f"{what} {value!r} is ambiguous -- it matches node ids {matches}. "
            f"Address it by id instead."
        )

    if s.startswith("#"):
        nid = s[1:]
        if nid in workflow:
            return nid
        raise ComfyWorkflowError(
            f"no node with id {nid!r}. Available ids: {sorted(workflow)}."
        )
    if s.startswith("title:"):
        title = s[len("title:"):]
        return _unique(
            [
                nid
                for nid, node in workflow.items()
                if isinstance(node, dict)
                and node.get("_meta", {}).get("title") == title
            ],
            "title",
            title,
        )
    if s.startswith("class:"):
        ct = s[len("class:"):]
        return _unique(
            [
                nid
                for nid, node in workflow.items()
                if isinstance(node, dict) and node.get("class_type") == ct
            ],
            "class_type",
            ct,
        )
    if s in workflow:
        return s
    return _unique(
        [
            nid
            for nid, node in workflow.items()
            if isinstance(node, dict) and node.get("_meta", {}).get("title") == s
        ],
        "id or title",
        s,
    )


def _selector_from_item(item: dict) -> str:
    if "id" in item:
        return f"#{item['id']}"
    if "title" in item:
        return f"title:{item['title']}"
    if "class" in item:
        return f"class:{item['class']}"
    if "node" in item:
        return str(item["node"])
    raise ComfyWorkflowError(
        "each injection item needs one of: 'node' (id/title/selector), 'id', "
        "'title', or 'class'."
    )


def _normalize_params(params: Any) -> List[dict]:
    """Normalize the flexible `params` argument into a canonical list of
    `{"node": <selector>, "inputs": {field: value}}` injections.

    Accepted forms:
      - a list of `{"node"/"id"/"title"/"class": ..., "inputs": {...}}`
        (or `{..., "field": f, "value": v}` shorthand);
      - a dict `{selector: {field: value, ...}}`;
      - a dict `{"selector.field": value, ...}` (dotted, scalar values).
    """
    if params is None:
        return []
    if isinstance(params, dict):
        out: List[dict] = []
        for key, value in params.items():
            if isinstance(value, dict):
                out.append({"node": str(key), "inputs": dict(value)})
            else:
                if "." not in str(key):
                    raise ComfyWorkflowError(
                        f"param key {key!r} maps to a scalar, so it must be "
                        f"'selector.field' (e.g. 'title:Positive.text'); or map "
                        f"the selector to a {{field: value}} dict instead."
                    )
                sel, fieldname = str(key).rsplit(".", 1)
                out.append({"node": sel, "inputs": {fieldname: value}})
        return out
    if isinstance(params, (list, tuple)):
        out = []
        for item in params:
            if not isinstance(item, dict):
                raise ComfyWorkflowError(
                    f"each injection must be a dict, got {type(item).__name__}"
                )
            inputs = item.get("inputs")
            if inputs is None:
                if "field" in item and "value" in item:
                    inputs = {item["field"]: item["value"]}
                else:
                    raise ComfyWorkflowError(
                        f"injection {item!r} has no 'inputs' dict (or "
                        f"'field'/'value' pair)."
                    )
            out.append({"node": _selector_from_item(item), "inputs": dict(inputs)})
        return out
    raise ComfyWorkflowError(
        f"params must be a list or dict, got {type(params).__name__}"
    )


def inject_params(workflow: Dict[str, dict], params: Any) -> Dict[str, dict]:
    """Return a DEEP COPY of `workflow` with every injection applied. Each
    injection addresses a node (by id/title/class), then sets one or more of
    its `inputs`. Raises `ComfyWorkflowError` if a target node does not
    resolve or a target input widget is absent (typo guard)."""
    wf = copy.deepcopy(workflow)
    for inj in _normalize_params(params):
        node_id = resolve_node(wf, inj["node"])
        node = wf[node_id]
        inputs = node.setdefault("inputs", {})
        for fieldname, value in inj["inputs"].items():
            if fieldname not in inputs:
                raise ComfyWorkflowError(
                    f"node '{node_id}' ({node.get('class_type')}) has no input "
                    f"'{fieldname}' to inject into. Available inputs: "
                    f"{sorted(inputs)}. (API-format workflows list every widget; "
                    f"if this is a new widget, add it to the JSON first.)"
                )
            inputs[fieldname] = value
    return wf


def collect_model_references(workflow: Dict[str, dict]) -> List[ModelRef]:
    """Every model filename a recognized loader node references (literal
    string widgets only -- `[node, idx]` links are connections, not files)."""
    refs: List[ModelRef] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        fields = _LOADER_FILENAME_FIELDS.get(str(node.get("class_type")))
        if not fields:
            continue
        inputs = node.get("inputs", {})
        for fieldname in fields:
            value = inputs.get(fieldname)
            if isinstance(value, str) and value:
                refs.append(
                    ModelRef(node_id, str(node["class_type"]), fieldname, value)
                )
    return refs


def validate_workflow(
    workflow: Dict[str, dict],
    *,
    strict_models: Optional[bool] = None,
    extra_known_models: Optional[Sequence[str]] = None,
) -> ValidationReport:
    """Validate a workflow's structure and its model references against the
    offline-bundle manifest (∪ `extra_known_models`, see `known_model_files`).

    `strict_models` defaults to True in mock mode (the sandbox's job is to
    catch a broken recipe before Phase 8) and False in real mode (ComfyUI's
    own `/prompt` validation is the authority there, and a not-yet-manifested
    toolkit file should warn, not block). Raises `ComfyWorkflowError` on a
    structural problem, or on an unknown model file when strict.
    """
    if strict_models is None:
        strict_models = config.component_mode("comfy") == "mock"
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or "class_type" not in node:
            raise ComfyWorkflowError(
                f"node '{node_id}' is not a valid API-format node "
                f"(needs a 'class_type')."
            )
    refs = collect_model_references(workflow)
    known = known_model_files(extra_known_models)
    unknown = [r for r in refs if r.filename not in known]
    if unknown:
        detail = ", ".join(
            f"{r.filename} (node {r.node_id} {r.class_type}.{r.field})"
            for r in unknown
        )
        message = (
            f"workflow references model file(s) not in the offline-bundle "
            f"manifest: {detail}. Known files: {sorted(known)}. Add the file to "
            f"config.COMFY_AUX_MODEL_FILES (or MODEL_TABLE) and ship it in the "
            f"bundle."
        )
        if strict_models:
            raise ComfyWorkflowError(message)
        log.warning("%s", message)
    return ValidationReport(
        node_count=len(workflow), model_refs=refs, unknown_models=unknown
    )


# =============================================================================
# Results + progress event types
# =============================================================================


@dataclass
class ComfyImage:
    """One result image fetched from ComfyUI (or a mock placeholder). `data`
    is the raw PNG/JPEG bytes; `path` is set once `save()`d to disk."""

    filename: str
    subfolder: str = ""
    type: str = "output"
    data: bytes = b""
    path: Optional[Path] = None
    node_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def save(self, directory: Union[str, os.PathLike]) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / self.filename
        stem, suffix = dest.stem, dest.suffix
        counter = 1
        while dest.exists():
            dest = directory / f"{stem}_{counter}{suffix}"
            counter += 1
        dest.write_bytes(self.data)
        self.path = dest
        return dest

    @property
    def size(self) -> Optional[Tuple[int, int]]:
        if not self.data:
            return None
        from PIL import Image

        with Image.open(io.BytesIO(self.data)) as img:
            return img.size

    def public_ref(self) -> dict:
        return {
            "filename": self.filename,
            "subfolder": self.subfolder,
            "type": self.type,
            "node_id": self.node_id,
            "path": str(self.path) if self.path else None,
        }


@dataclass
class UploadedImage:
    """The reference ComfyUI returns after an `/upload/image`, to drop into a
    LoadImage node's `image` widget."""

    name: str
    subfolder: str = ""
    type: str = "input"


@dataclass
class ProgressEvent:
    """One tracked-execution event handed to `on_progress` / applied to a
    `ComfyJob`. `type` is start | executing | progress | executed | cached |
    preview | complete."""

    type: str
    node: Optional[str] = None
    value: int = 0
    max: int = 0
    fraction: Optional[float] = None
    prompt_id: Optional[str] = None
    message: str = ""
    # `run_workflow` fills these in for a "progress" event: the type of the node
    # whose bar it is, and whether that bar is the job itself (KI-228). Loading an
    # add-on or reading the photo's lines sends bars too, each up to 100 %.
    node_type: str = ""
    main: bool = True


SAMPLER_NODES = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced", "XlabsSampler"}
UPSCALE_NODES = {"ImageUpscaleWithModel"}


def main_nodes(workflow: Dict[str, dict]) -> set:
    """The ids of the nodes whose progress bar is the job itself: the sampler, or
    the upscaler in a recipe without one. Empty for a quick tool with neither."""
    for types in (SAMPLER_NODES, UPSCALE_NODES):
        found = {str(i) for i, node in workflow.items()
                 if isinstance(node, dict) and node.get("class_type") in types}
        if found:
            return found
    return set()


def _emit(on_event: Optional[Callable[[ProgressEvent], None]], event: ProgressEvent) -> None:
    """Call a progress callback, swallowing its errors (progress is
    best-effort and must never abort a running job)."""
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:  # noqa: BLE001 -- a progress hook must not break the run
        log.debug("comfy progress callback raised (ignored)", exc_info=True)


# =============================================================================
# The pollable job + registry (task item 5)
# =============================================================================

JOB_PENDING = "pending"
JOB_RUNNING = "running"
JOB_COMPLETE = "complete"
JOB_ERROR = "error"
JOB_CANCELLED = "cancelled"
_JOB_TERMINAL = frozenset({JOB_COMPLETE, JOB_ERROR, JOB_CANCELLED})


@dataclass
class ComfyJob:
    """One image/video job's live progress, polled by the frontend. The worker
    thread and the polling request handler touch it from different threads, so
    every access goes through `_lock` and `to_public()` returns a coherent
    snapshot."""

    id: str
    workflow: str
    status: str = JOB_PENDING
    progress: float = 0.0  # 0..1
    step: int = 0
    total_steps: int = 0
    node: str = ""
    images: List[ComfyImage] = field(default_factory=list)
    error: str = ""
    error_type: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_running(self) -> None:
        with self._lock:
            self.status = JOB_RUNNING
            self.error = ""
            self.error_type = ""

    def update(
        self,
        *,
        step: Optional[int] = None,
        total: Optional[int] = None,
        node: Optional[str] = None,
        fraction: Optional[float] = None,
    ) -> None:
        with self._lock:
            if self.status not in _JOB_TERMINAL:
                self.status = JOB_RUNNING
            if step is not None:
                self.step = int(step)
            if total is not None:
                self.total_steps = int(total)
            if node is not None:
                self.node = str(node)
            if fraction is not None:
                self.progress = max(0.0, min(1.0, float(fraction)))
            elif total:
                self.progress = max(0.0, min(1.0, self.step / float(total)))

    def set_node(self, node: Optional[str]) -> None:
        with self._lock:
            if node:
                self.node = str(node)

    def complete(self, images: List[ComfyImage]) -> None:
        with self._lock:
            self.status = JOB_COMPLETE
            self.progress = 1.0
            self.images = list(images)
            self.node = ""

    def fail(self, error: str, *, error_type: str = "") -> None:
        with self._lock:
            self.status = JOB_ERROR
            self.error = str(error)
            self.error_type = error_type

    def cancel(self) -> None:
        with self._lock:
            if self.status not in _JOB_TERMINAL:
                self.status = JOB_CANCELLED

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self.status in _JOB_TERMINAL

    def to_public(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "workflow": self.workflow,
                "status": self.status,
                "progress": round(self.progress, 4),
                "step": self.step,
                "total_steps": self.total_steps,
                "node": self.node,
                "images": [img.public_ref() for img in self.images],
                "error": self.error,
                "error_type": self.error_type,
                "meta": dict(self.meta),
            }


class ProgressRegistry:
    """In-memory, thread-safe registry of `ComfyJob`s (ephemeral -- lives only
    while the server runs, like everything else). Bounded so a long session
    can't accumulate jobs without limit (oldest evicted)."""

    def __init__(self, max_jobs: int = 256) -> None:
        self._jobs: Dict[str, ComfyJob] = {}
        self._order: List[str] = []
        self._max = max_jobs
        self._lock = threading.Lock()

    def create(self, workflow_name: str, meta: Optional[dict] = None) -> ComfyJob:
        job = ComfyJob(
            id=f"comfy-{uuid.uuid4().hex[:12]}",
            workflow=workflow_name,
            meta=dict(meta or {}),
        )
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._max:
                oldest = self._order.pop(0)
                self._jobs.pop(oldest, None)
        return job

    def get(self, job_id: str) -> Optional[ComfyJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def public_all(self) -> List[dict]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j.to_public() for j in jobs]

    def drop(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
            if job_id in self._order:
                self._order.remove(job_id)


_registry: Optional[ProgressRegistry] = None
_registry_guard = threading.Lock()


def get_registry() -> ProgressRegistry:
    global _registry
    with _registry_guard:
        if _registry is None:
            _registry = ProgressRegistry()
        return _registry


def _apply_event_to_job(job: Optional[ComfyJob], event: ProgressEvent) -> None:
    if job is None:
        return
    if event.type == "start":
        job.mark_running()
    elif event.type == "progress":
        job.update(
            step=event.value, total=event.max, node=event.node, fraction=event.fraction
        )
    elif event.type in ("executing", "executed"):
        job.set_node(event.node)


# =============================================================================
# The REAL HTTP + WebSocket client
# =============================================================================


class _StallWatch:
    """KI-160: tells a prompt that will never run from a slow one, while
    `ComfyClient._track` waits on it.

    Any event for the prompt is a sign of life. Once the prompt has been quiet
    for a check interval, `/queue` is read every interval: if something is
    running (this prompt loading a model or in a long node, or another prompt
    ahead of it), that is a sign of life too. Only a prompt still waiting in
    the queue with nothing running, and no sign of life for `stall_s` seconds,
    is stalled. A `/queue` that can't be read, or a prompt in neither list,
    decides nothing (the execution timeout still applies)."""

    def __init__(self, client: "ComfyClient", prompt_id: str) -> None:
        self._client = client
        self._prompt_id = prompt_id
        self._limit = float(client._stall_s or 0.0)
        self._every = max(0.5, float(client._stall_check_s or 5.0))
        self._quiet_since = client._clock()
        self._next_check = self._quiet_since + self._every

    def alive(self) -> None:
        self._quiet_since = self._client._clock()
        self._next_check = self._quiet_since + self._every

    def window(self) -> float:
        """The longest the WebSocket may wait for a message before the next check."""
        if self._limit <= 0:
            return 5.0
        return max(0.1, self._next_check - self._client._clock())

    def check(self) -> None:
        if self._limit <= 0:
            return
        now = self._client._clock()
        if now < self._next_check:
            return
        self._next_check = now + self._every
        try:
            running, pending = self._client.queue_snapshot()
        except Exception as exc:  # noqa: BLE001 -- a check that can't read /queue decides nothing
            log.debug("stall check: /queue unreadable (%s)", exc)
            return
        if running:
            self._quiet_since = now  # something runs: this prompt, or one ahead of it
            return
        if self._prompt_id not in pending:
            return  # neither waiting nor running: not a stall (the timeout still applies)
        waited = now - self._quiet_since
        if waited >= self._limit:
            raise ComfyStalledError(
                f"prompt {self._prompt_id} sat in ComfyUI's queue for {waited:.0f}s with "
                f"nothing running and no progress ({len(pending)} prompt(s) waiting): its "
                f"prompt worker is dead or its queue is stuck (KI-160; limit "
                f"OFFLINE_AI_COMFY_STALL_S={self._limit:.0f})",
                prompt_id=self._prompt_id, waited_s=waited,
            )


class ComfyClient:
    """REAL client for a running ComfyUI's HTTP + WebSocket API.

    `http_transport` (an `httpx` transport) and `ws_factory` (a callable
    `url -> websocket`) are injectable so request building, prompt submission,
    WebSocket tracking, OOM/node-error classification, image fetching, and
    uploads are all pytest-verifiable without a real engine. On hardware both
    are None: httpx talks to localhost and `websocket-client` opens the WS.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        client_id: Optional[str] = None,
        http_transport: Optional[httpx.BaseTransport] = None,
        ws_factory: Optional[Callable[[str], Any]] = None,
        http_timeout_s: Optional[float] = None,
        execution_timeout_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        stall_s: Optional[float] = None,
        stall_check_s: Optional[float] = None,
    ) -> None:
        self.base_url = (base_url or config.COMFY_BASE_URL).rstrip("/")
        self.client_id = client_id or uuid.uuid4().hex
        self._transport = http_transport
        self._ws_factory = ws_factory
        self._http_timeout = (
            http_timeout_s if http_timeout_s is not None else config.COMFY_HTTP_TIMEOUT_S
        )
        self._exec_timeout = (
            execution_timeout_s
            if execution_timeout_s is not None
            else config.COMFY_EXECUTION_TIMEOUT_S
        )
        self._clock = clock
        # KI-160: the stall check (0 turns it off) and how often it reads /queue.
        self._stall_s = stall_s if stall_s is not None else config.COMFY_STALL_S
        self._stall_check_s = (
            stall_check_s if stall_check_s is not None else config.COMFY_STALL_CHECK_S
        )
        self._reactor_loaded = False  # KI-174: a ReActor recipe ran since the last /free
        self.submitted = 0  # how many prompts this client has queued

    @property
    def ws_url(self) -> str:
        return self._ws_url_for(self.client_id)

    def _ws_url_for(self, client_id: str) -> str:
        scheme = "wss" if self.base_url.startswith("https") else "ws"
        host = self.base_url.split("://", 1)[-1]
        return f"{scheme}://{host}/ws?clientId={client_id}"

    def _http(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self._http_timeout, connect=5.0),
            transport=self._transport,
        )

    def _not_running(self, exc: Exception) -> ComfyNotRunningError:
        return ComfyNotRunningError(
            f"ComfyUI is not reachable at {self.base_url} ({exc}). Image/video "
            f"jobs lazy-load through the Model Manager -- call "
            f"manager.acquire(product_id, ['image_*']) first (it starts the "
            f"ComfyUI portable)."
        )

    # -- prompt submission ----------------------------------------------------

    def submit_prompt(self, workflow: Dict[str, dict], *, client_id: Optional[str] = None) -> str:
        """POST the workflow to `/prompt`; return its `prompt_id`. A
        validation failure (unknown node, missing link) raises
        `ComfyPromptRejectedError` with ComfyUI's `node_errors`. `client_id`
        names the WebSocket that gets its progress (default: the client's)."""
        payload = {"prompt": workflow, "client_id": client_id or self.client_id}
        try:
            with self._http() as client:
                resp = client.post("/prompt", json=payload)
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc
        if resp.status_code >= 400:
            body: dict = {}
            try:
                body = resp.json()
            except (json.JSONDecodeError, ValueError):
                pass
            node_errors = body.get("node_errors") or {}
            raise ComfyPromptRejectedError(
                f"ComfyUI rejected the workflow (HTTP {resp.status_code}): "
                f"{_format_prompt_error(body.get('error')) or resp.text[:400]}"
                + (f"; node_errors={_format_node_errors(node_errors)}" if node_errors else ""),
                node_errors=node_errors,
            )
        body = resp.json()
        node_errors = body.get("node_errors") or {}
        if node_errors:
            raise ComfyPromptRejectedError(
                f"ComfyUI reported node errors: {_format_node_errors(node_errors)}",
                node_errors=node_errors,
            )
        prompt_id = body.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"ComfyUI /prompt returned no prompt_id: {body}")
        if any(str(node.get("class_type", "")).startswith("ReActor") for node in workflow.values()):
            self._reactor_loaded = True
        self.submitted += 1
        return str(prompt_id)

    # -- WebSocket tracking ---------------------------------------------------

    def _open_ws(self, client_id: Optional[str] = None) -> Any:
        url = self._ws_url_for(client_id or self.client_id)
        if self._ws_factory is not None:
            return self._ws_factory(url)
        try:
            import websocket  # websocket-client
        except ImportError as exc:  # pragma: no cover -- only the real path
            raise ComfyError(
                "the real ComfyUI driver needs the 'websocket-client' package "
                "for progress tracking (it is in requirements.txt). Install it "
                "into the production env / wheelhouse."
            ) from exc
        ws = websocket.WebSocket()
        ws.connect(url, timeout=self._http_timeout)
        return ws

    def _track(
        self,
        ws: Any,
        prompt_id: str,
        on_event: Optional[Callable[[ProgressEvent], None]],
        timeout: float,
    ) -> Dict[str, List[dict]]:
        """Consume WebSocket events until this prompt finishes (an `executing`
        with `node is None`), returning `{node_id: [image dicts]}`. Raises the
        typed execution/OOM/timeout errors."""
        deadline = self._clock() + timeout
        outputs: Dict[str, List[dict]] = {}
        set_timeout = getattr(ws, "settimeout", None)
        stall = _StallWatch(self, prompt_id)
        while True:
            job_context.check_cancelled()  # KI-002: a wipe stops the wait here
            stall.check()  # KI-160: raises ComfyStalledError
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise ComfyTimeoutError(
                    f"ComfyUI execution exceeded {timeout:.0f}s (prompt "
                    f"{prompt_id}). Raise OFFLINE_AI_COMFY_EXECUTION_TIMEOUT_S "
                    f"if a heavy workflow is just slow."
                )
            if set_timeout is not None:
                try:
                    set_timeout(min(remaining, 5.0, stall.window()))
                except Exception:  # noqa: BLE001 -- best-effort recv timeout
                    pass
            try:
                message = ws.recv()
            except Exception as exc:  # noqa: BLE001
                if "timeout" in type(exc).__name__.lower():
                    continue  # no message this window; re-check the deadline
                raise ComfyError(
                    f"WebSocket error while tracking prompt {prompt_id}: {exc}"
                ) from exc
            if isinstance(message, (bytes, bytearray)):
                # A binary preview image frame.
                stall.alive()
                _emit(on_event, ProgressEvent(type="preview", prompt_id=prompt_id))
                continue
            if not message:
                break  # connection closed; fall through to history
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            body = data.get("data")
            if isinstance(body, dict) and body.get("prompt_id") == prompt_id:
                stall.alive()  # an event for this prompt: it is moving
            done = self._handle_ws_message(data, prompt_id, outputs, on_event)
            if done:
                break
        return outputs

    def _handle_ws_message(
        self,
        data: dict,
        prompt_id: str,
        outputs: Dict[str, List[dict]],
        on_event: Optional[Callable[[ProgressEvent], None]],
    ) -> bool:
        """Handle one parsed WS message; return True when this prompt is done."""
        mtype = data.get("type")
        d = data.get("data") or {}
        mpid = d.get("prompt_id")
        if mpid is not None and mpid != prompt_id:
            return False  # an event for a different prompt (be defensive)
        if mtype == "execution_start":
            _emit(on_event, ProgressEvent(type="start", prompt_id=prompt_id))
        elif mtype == "execution_cached":
            _emit(
                on_event,
                ProgressEvent(
                    type="cached", prompt_id=prompt_id, message=str(d.get("nodes"))
                ),
            )
        elif mtype == "progress":
            value = int(d.get("value", 0))
            maximum = int(d.get("max", 0))
            fraction = value / maximum if maximum else None
            _emit(
                on_event,
                ProgressEvent(
                    type="progress",
                    node=d.get("node"),
                    value=value,
                    max=maximum,
                    fraction=fraction,
                    prompt_id=prompt_id,
                ),
            )
        elif mtype == "executing":
            node = d.get("node")
            if node is None:
                _emit(on_event, ProgressEvent(type="executing", node=None, prompt_id=prompt_id))
                return True  # this prompt finished executing
            _emit(on_event, ProgressEvent(type="executing", node=str(node), prompt_id=prompt_id))
        elif mtype == "executed":
            node = str(d.get("node"))
            images = _output_files(d.get("output"))
            if images:
                outputs.setdefault(node, []).extend(images)
            _emit(on_event, ProgressEvent(type="executed", node=node, prompt_id=prompt_id))
        elif mtype == "execution_error":
            raise self._classify_execution_error(d)
        elif mtype == "execution_interrupted":
            job_context.check_cancelled()  # it was this job's own cancel
            raise ComfyExecutionError(
                f"ComfyUI reported the execution was interrupted (prompt "
                f"{prompt_id}, node {d.get('node_id')}).",
                node_id=d.get("node_id"),
                node_type=d.get("node_type"),
            )
        return False

    @staticmethod
    def _classify_execution_error(d: dict) -> ComfyExecutionError:
        exc_type = str(d.get("exception_type", ""))
        exc_msg = str(d.get("exception_message", ""))
        node_id = d.get("node_id")
        node_type = d.get("node_type")
        traceback = d.get("traceback")
        blob = f"{exc_type} {exc_msg}".lower()
        oom_markers = (
            "out of memory",
            "outofmemory",
            "cuda error: out of memory",
            "hip out of memory",
            "cublas_status_alloc_failed",
            "cudamalloc",
            "not enough memory",
        )
        readable = (
            f"ComfyUI node '{node_type or '?'}' (id {node_id}) failed: "
            f"{exc_type}: {exc_msg}"
        )
        oom = any(marker in blob for marker in oom_markers)
        # KI-112: an OOM that ComfyUI caught itself can come back as a device
        # mismatch, so it is counted as one too (see _OOM_DEVICE_MISMATCH_RE).
        mismatch = not oom and _OOM_DEVICE_MISMATCH_RE.search(blob) is not None
        if oom or mismatch:
            if mismatch:
                readable += (
                    " -- a GPU input meeting CPU weights: ComfyUI ran out of memory, "
                    "retried tiled, and left the weights on the CPU (KI-112)"
                )
            return ComfyOutOfMemoryError(
                readable
                + " -- OUT OF MEMORY. Retry with the lighter workflow variant "
                "(Q5_K_S / lower resolution / sequential passes); see "
                "run_workflow_with_fallback and design doc §4.3.",
                node_id=node_id,
                node_type=node_type,
                exception_type=exc_type,
                exception_message=exc_msg,
                traceback=traceback,
            )
        return ComfyExecutionError(
            readable,
            node_id=node_id,
            node_type=node_type,
            exception_type=exc_type,
            exception_message=exc_msg,
            traceback=traceback,
        )

    # -- history + image fetch ------------------------------------------------

    def get_history(self, prompt_id: str) -> dict:
        try:
            with self._http() as client:
                resp = client.get(f"/history/{prompt_id}")
                resp.raise_for_status()
                return resp.json()
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc

    def fetch_image(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes:
        params = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        try:
            with self._http() as client:
                resp = client.get("/view", params=params)
                if resp.status_code == 404:
                    log.error("ComfyUI no longer has the result %s", params)
                    raise ComfyError(RESULT_GONE_MSG)
                resp.raise_for_status()
                return resp.content
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc

    def _collect_images(
        self,
        outputs: Dict[str, List[dict]],
        save_dir: Optional[Path],
        workflow_name: str,
    ) -> List[ComfyImage]:
        images: List[ComfyImage] = []
        for node_id, image_dicts in outputs.items():
            for img in image_dicts:
                filename = img.get("filename")
                if not filename:
                    continue
                subfolder = img.get("subfolder", "")
                folder_type = img.get("type", "output")
                data = self.fetch_image(filename, subfolder, folder_type)
                result = ComfyImage(
                    filename=filename,
                    subfolder=subfolder,
                    type=folder_type,
                    data=data,
                    node_id=node_id,
                    meta={"workflow": workflow_name, "mode": "real"},
                )
                if save_dir is not None:
                    result.save(save_dir)
                images.append(result)
        return images

    # -- the high-level execute ----------------------------------------------

    def execute_workflow(
        self,
        workflow: Dict[str, dict],
        *,
        workflow_name: str = "workflow",
        on_event: Optional[Callable[[ProgressEvent], None]] = None,
        save_dir: Optional[Union[str, os.PathLike]] = None,
        timeout_s: Optional[float] = None,
    ) -> List[ComfyImage]:
        """Open the WS, submit the prompt, track execution to completion, then
        fetch every output image. Raises the typed workflow/execution/OOM
        errors."""
        timeout = timeout_s if timeout_s is not None else self._exec_timeout
        save_path = Path(save_dir) if save_dir is not None else None
        # The WS is opened before any HTTP call, so a down engine surfaces
        # here first -- convert the raw socket/handshake failure to the typed
        # ComfyNotRunningError (a ComfyError) the rest of the API promises, so
        # run_workflow's handler marks the job failed instead of leaking a
        # bare ConnectionRefusedError. A ComfyError from _open_ws (e.g. the
        # websocket-client package missing) is re-raised unchanged.
        # KI-041: each run opens its own WebSocket under its own clientId and
        # submits its prompt under that id. ComfyUI keeps one socket per id
        # and sends a prompt's progress to the id it was submitted with, so
        # two runs at once (two products, two tabs) no longer take each
        # other's socket -- one of them used to hear nothing and time out.
        run_client_id = uuid.uuid4().hex
        try:
            ws = self._open_ws(run_client_id)
        except ComfyError:
            raise
        except Exception as exc:  # noqa: BLE001 -- connect refused / handshake failed
            raise self._not_running(exc) from exc
        stop_interrupting = lambda: None  # noqa: E731
        try:
            prompt_id = self.submit_prompt(workflow, client_id=run_client_id)
            # KI-002: if a session wipe cancels this job, take its prompt off
            # ComfyUI's queue, or interrupt it if it is the one running.
            stop_interrupting = job_context.on_cancel(lambda: self.interrupt(prompt_id))
            try:
                outputs = self._track(ws, prompt_id, on_event, timeout)
            except ComfyExecutionError:
                raise  # ComfyUI ended this prompt itself
            except ComfyError:
                # A timeout (KI-043), a stall (KI-160) or a lost socket: nobody waits
                # for this prompt any more. Off the queue with it, or interrupt it,
                # or it keeps the GPU and the next job waits behind it.
                self.interrupt(prompt_id)
                raise
        finally:
            stop_interrupting()
            _close_ws_quietly(ws)
        # The WS can miss the final `executed` (e.g. cached outputs); the
        # history is the authoritative record, so merge it in.
        try:
            history = self.get_history(prompt_id)
            outputs = _merge_history_outputs(outputs, history, prompt_id)
        except Exception:  # noqa: BLE001 -- history is a best-effort backstop
            log.debug("history fetch failed after execution (using WS outputs)", exc_info=True)
        images = self._collect_images(outputs, save_path, workflow_name)
        _emit(on_event, ProgressEvent(type="complete", fraction=1.0, prompt_id=prompt_id))
        return images

    # -- uploads + memory -----------------------------------------------------

    def upload_image(
        self,
        path: Union[str, os.PathLike],
        *,
        subfolder: str = "",
        overwrite: bool = True,
        name: Optional[str] = None,
    ) -> UploadedImage:
        """POST the file to `/upload/image`, stored as `name` (default: the
        file's own name)."""
        p = Path(path)
        if not p.is_file():
            raise ComfyFilesMissingError(f"input image not found: {p}")
        stored = name or p.name
        files = {"image": (stored, p.read_bytes(), _guess_image_mime(p))}
        data = {"overwrite": "true" if overwrite else "false"}
        if subfolder:
            data["subfolder"] = subfolder
        try:
            with self._http() as client:
                resp = client.post("/upload/image", files=files, data=data)
                resp.raise_for_status()
                body = resp.json()
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc
        return UploadedImage(
            name=body.get("name", stored),
            subfolder=body.get("subfolder", subfolder),
            type=body.get("type", "input"),
        )

    def interrupt(self, prompt_id: str) -> None:
        """Stop one prompt (KI-002, KI-043): delete it from the queue if it is still
        waiting, or POST `/interrupt` if it is the one running (`/interrupt`
        stops whatever runs, so it is sent only when that is this prompt).
        Best effort: errors are logged, never raised."""
        try:
            with self._http() as client:
                client.post("/queue", json={"delete": [prompt_id]})
                queue = client.get("/queue").json()
                running = queue.get("queue_running") or []
                if any(isinstance(item, (list, tuple)) and len(item) > 1
                       and item[1] == prompt_id for item in running):
                    client.post("/interrupt")
                    log.info("ComfyUI: interrupted prompt %s (its job has ended)", prompt_id)
        except Exception as exc:  # noqa: BLE001 -- best effort; the job ends anyway
            log.warning("ComfyUI: could not interrupt prompt %s: %s", prompt_id, exc)

    def free_memory(self, *, unload_models: bool = True, free_memory: bool = True) -> None:
        """POST `/free` -- unload models + soft-clear ComfyUI's cache. Safe to
        call when ComfyUI is not running (connection errors are swallowed --
        the Model Manager invokes this unconditionally as a release safety
        net)."""
        payload = {"unload_models": unload_models, "free_memory": free_memory}
        try:
            with self._http() as client:
                resp = client.post("/free", json=payload)
                resp.raise_for_status()
            log.info("ComfyUI /free called (unload_models=%s, free_memory=%s)",
                     unload_models, free_memory)
        except httpx.ConnectError:
            log.info("ComfyUI /free: server not reachable -- nothing to free (ok)")
            self._reactor_loaded = False  # its models went with the process
            return
        except httpx.HTTPError as exc:
            log.warning("ComfyUI /free call failed: %s (continuing)", exc)
        self._apply_free_now()

    def _apply_free_now(self) -> None:
        """Queue one tiny prompt after `/free`, for two things `/free` can't do alone.

        KI-176: `/free` only sets a flag. ComfyUI's worker reads it after each prompt,
        tidies up, then sleeps until a prompt comes (up to 1,000 s); a flag set while it
        tidied up woke nobody, and the card stayed full. A queued prompt always wakes it,
        and the flag is read right after.

        KI-174: ReActor keeps its face models (about 2 GB of VRAM) in variables of its
        own, which `/free` doesn't reach. Its ReActorUnload node drops them."""
        prompt: Dict[str, dict] = {
            # A new colour each time: ComfyUI skips a prompt it has just run.
            "1": {"class_type": "EmptyImage", "inputs": {
                "width": 16, "height": 16, "batch_size": 1,
                "color": uuid.uuid4().int % 0xFFFFFF}},
            "3": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
        }
        if self._reactor_loaded:
            prompt["2"] = {"class_type": "ReActorUnload", "inputs": {"trigger": ["1", 0]}}
            prompt["3"]["inputs"]["source"] = ["2", 0]
        try:
            self.submit_prompt(prompt)
        except (ComfyError, httpx.HTTPError) as exc:
            log.warning("ComfyUI may free the card late: %s (continuing)", exc)
        self._reactor_loaded = False

    def system_stats(self) -> dict:
        try:
            with self._http() as client:
                resp = client.get("/system_stats")
                resp.raise_for_status()
                return resp.json()
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc

    def queue_status(self) -> Tuple[int, int]:
        """How many prompts ComfyUI is running and how many wait (`GET /queue`)."""
        running, pending = self.queue_snapshot()
        return len(running), len(pending)

    def queue_snapshot(self) -> Tuple[List[str], List[str]]:
        """The ids of the prompts ComfyUI is running and of those waiting
        (`GET /queue`; each entry is `[number, prompt_id, prompt, ...]`)."""
        try:
            with self._http() as client:
                resp = client.get("/queue")
                resp.raise_for_status()
                body = resp.json()
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc

        def ids(items: Any) -> List[str]:
            return [str(item[1]) for item in (items or [])
                    if isinstance(item, (list, tuple)) and len(item) > 1]

        return ids(body.get("queue_running")), ids(body.get("queue_pending"))


def _format_prompt_error(error: Any) -> str:
    """Render ComfyUI's `/prompt` 400 `error` field readably. Real ComfyUI
    returns a dict (`{type, message, details, ...}`); older/edge cases return
    a plain string. Prefer the human message over the raw dict repr."""
    if isinstance(error, dict):
        message = error.get("message") or error.get("type") or ""
        details = error.get("details")
        return f"{message}{f' ({details})' if details else ''}".strip()
    return str(error) if error else ""


def _format_node_errors(node_errors: dict) -> str:
    parts = []
    for node_id, err in (node_errors or {}).items():
        if isinstance(err, dict):
            errors = err.get("errors") or []
            msgs = "; ".join(str(e.get("message", e)) for e in errors) if errors else str(err)
            parts.append(f"node {node_id} ({err.get('class_type', '?')}): {msgs}")
        else:
            parts.append(f"node {node_id}: {err}")
    return " | ".join(parts) or "(no detail)"


# The keys a node's output lists its saved files under: "images" (SaveImage and
# most nodes) and "gifs", where VideoHelperSuite's VHS_VideoCombine reports the
# mp4 it wrote (KI-040: reading "images" alone dropped every video result).
_OUTPUT_FILE_KEYS = ("images", "gifs")


def _output_files(node_out: Any) -> List[dict]:
    """Every file entry in one node's output (images first, then videos)."""
    if not isinstance(node_out, dict):
        return []
    files: List[dict] = []
    for key in _OUTPUT_FILE_KEYS:
        files.extend(node_out.get(key) or [])
    return files


def _merge_history_outputs(
    outputs: Dict[str, List[dict]], history: dict, prompt_id: str
) -> Dict[str, List[dict]]:
    entry = (history or {}).get(prompt_id) or {}
    hist_outputs = entry.get("outputs") or {}
    for node_id, node_out in hist_outputs.items():
        images = _output_files(node_out)
        if images and node_id not in outputs:
            outputs[node_id] = images
    return outputs


def _close_ws_quietly(ws: Any) -> None:
    close = getattr(ws, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:  # noqa: BLE001 -- teardown noise only
        log.debug("closing comfy websocket failed (ignored)", exc_info=True)


def _guess_image_mime(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "application/octet-stream")


# =============================================================================
# The MOCK client (sandbox behavior mock -- 01_SANDBOX_WORKFLOW.md §2)
# =============================================================================


class MockComfyClient:
    """Sandbox stand-in: no subprocess, no HTTP, no WebSocket. It validates
    the workflow, simulates a progress event stream, and returns Pillow
    placeholder PNGs labelled with the workflow name + injected params, so
    tests can assert the whole plumbing. OOM / node errors are triggered
    deterministically via a sentinel node (or `config.COMFY_MOCK_FORCE_OOM`),
    so the typed-exception and fallback paths run for real in the sandbox."""

    def __init__(self) -> None:
        self.calls: List[dict] = []
        self.uploads: List[dict] = []
        self.freed = 0
        # Like ComfyUI, which answers a request identical to the one before it from
        # its memory, with the names of the files it wrote then (KI-243).
        self._remembered: Tuple[str, List[dict]] = ("", [])

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _has_marker(workflow: Dict[str, dict], class_name: str, title: str) -> bool:
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            if node.get("class_type") == class_name:
                return True
            if node.get("_meta", {}).get("title") == title:
                return True
        return False

    def _wants_oom(self, workflow: Dict[str, dict]) -> bool:
        return bool(config.COMFY_MOCK_FORCE_OOM) or self._has_marker(
            workflow, MOCK_OOM_SENTINEL, MOCK_OOM_TITLE
        )

    def _wants_node_error(self, workflow: Dict[str, dict]) -> bool:
        return self._has_marker(workflow, MOCK_NODE_ERROR_SENTINEL, MOCK_NODE_ERROR_TITLE)

    @staticmethod
    def _first_node(workflow: Dict[str, dict], class_types: set) -> Optional[str]:
        for node_id, node in workflow.items():
            if isinstance(node, dict) and node.get("class_type") in class_types:
                return node_id
        return None

    @staticmethod
    def _output_prefix(workflow: Dict[str, dict]) -> str:
        """The first output node's `filename_prefix` (ComfyUI's default,
        "ComfyUI", when there is none), made safe for a file name."""
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            prefix = (node.get("inputs") or {}).get("filename_prefix")
            if isinstance(prefix, str) and prefix.strip():
                return _slug(Path(prefix.strip()).name)
        return "ComfyUI"

    @staticmethod
    def _param_summary(workflow: Dict[str, dict]) -> Dict[str, Any]:
        """A compact readout of the notable injected inputs, so a test can
        assert plumbing and the placeholder image can be labelled."""
        summary: Dict[str, Any] = {}
        interesting = (
            "text", "seed", "denoise", "width", "height", "batch_size",
            "cfg", "steps", "sampler_name", "lora_name", "strength_model",
            "filename_prefix", "image", "color",
        )
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            title = node.get("_meta", {}).get("title") or node.get("class_type", "?")
            for fieldname, value in (node.get("inputs") or {}).items():
                if fieldname in interesting and not isinstance(value, (list, dict)):
                    summary[f"{title}.{fieldname}"] = value
        return summary

    def _dimensions(self, workflow: Dict[str, dict]) -> Tuple[int, int, int]:
        width = height = None
        batch = 1
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs") or {}
            if isinstance(inputs.get("width"), (int, float)):
                width = int(inputs["width"])
            if isinstance(inputs.get("height"), (int, float)):
                height = int(inputs["height"])
            if isinstance(inputs.get("batch_size"), (int, float)):
                batch = max(1, min(4, int(inputs["batch_size"])))
        size = int(config.COMFY_MOCK_IMAGE_SIZE)
        return (width or size, height or size, batch)

    def _render_placeholder(
        self, width: int, height: int, workflow_name: str, summary: Dict[str, Any], index: int
    ) -> bytes:
        from PIL import Image, ImageDraw

        width = max(64, min(2048, width))
        height = max(64, min(2048, height))
        image = Image.new("RGB", (width, height), (32, 34, 40))
        draw = ImageDraw.Draw(image)
        draw.rectangle([2, 2, width - 3, height - 3], outline=(120, 130, 200), width=3)
        lines = [
            "OFFLINE AI - mock ComfyUI",
            f"workflow: {workflow_name}",
            f"placeholder #{index + 1} ({width}x{height})",
            "run EXECUTION_MODE='real' on the GPU box",
            "for a real render. Injected params:",
        ]
        for key, value in list(summary.items())[:8]:
            text = f"  {key} = {value}"
            lines.append(text if len(text) <= 48 else text[:45] + "...")
        y = 12
        for line in lines:
            draw.text((12, y), line, fill=(220, 224, 235))
            y += 16
            if y > height - 18:
                break
        out = io.BytesIO()
        image.save(out, format="PNG")
        return out.getvalue()

    # -- the client surface (mirrors ComfyClient) -----------------------------

    def submit_prompt(self, workflow: Dict[str, dict]) -> str:
        return "mock-" + hashlib.sha256(
            json.dumps(workflow, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]

    def execute_workflow(
        self,
        workflow: Dict[str, dict],
        *,
        workflow_name: str = "workflow",
        on_event: Optional[Callable[[ProgressEvent], None]] = None,
        save_dir: Optional[Union[str, os.PathLike]] = None,
        timeout_s: Optional[float] = None,
    ) -> List[ComfyImage]:
        prompt_id = self.submit_prompt(workflow)
        summary = self._param_summary(workflow)
        if self._remembered[0] == prompt_id:
            return self._answer_from_memory(workflow_name, save_dir)
        self.calls.append(
            {
                "action": "execute",
                "workflow": workflow_name,
                "prompt_id": prompt_id,
                "nodes": list(workflow.keys()),
                "params": summary,
            }
        )
        _emit(on_event, ProgressEvent(type="start", prompt_id=prompt_id))

        steps = max(1, int(config.COMFY_MOCK_STEPS))
        delay = float(config.COMFY_MOCK_STEP_DELAY_S)
        oom = self._wants_oom(workflow)
        node_error = self._wants_node_error(workflow)
        sampler = (self._first_node(workflow, SAMPLER_NODES)
                   or self._first_node(workflow, UPSCALE_NODES) or next(iter(workflow), "1"))

        for i in range(1, steps + 1):
            if delay > 0:
                time.sleep(delay)
            job_context.check_cancelled()  # KI-002: a wipe stops the run here
            _emit(
                on_event,
                ProgressEvent(
                    type="progress",
                    node=sampler,
                    value=i,
                    max=steps,
                    fraction=i / steps,
                    prompt_id=prompt_id,
                ),
            )
            if (oom or node_error) and i >= max(1, steps // 2):
                if oom:
                    raise ComfyOutOfMemoryError(
                        "CUDA out of memory (SIMULATED in EXECUTION_MODE='mock') "
                        "-- the sampler ran out of VRAM. Retry with the lighter "
                        "workflow variant (Q5_K_S / lower resolution); see "
                        "run_workflow_with_fallback and design doc §4.3.",
                        node_id=sampler,
                        node_type="KSampler",
                        exception_type="torch.cuda.OutOfMemoryError",
                        exception_message="CUDA out of memory (simulated)",
                    )
                raise ComfyExecutionError(
                    "node execution failed (SIMULATED in EXECUTION_MODE='mock').",
                    node_id=sampler,
                    node_type="KSampler",
                    exception_type="RuntimeError",
                    exception_message="simulated node failure",
                )

        width, height, batch = self._dimensions(workflow)
        save_path = Path(save_dir) if save_dir is not None else _default_results_dir()
        save_node = self._first_node(workflow, {"SaveImage", "PreviewImage"}) or sampler
        # Like ComfyUI, name each result after the recipe's filename_prefix and
        # keep a copy in the (stand-in) output/ folder, so the app's per-run
        # delete and sweep (KI-003) run for real in mock mode.
        prefix = self._output_prefix(workflow)
        output_dir = _mock_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        images: List[ComfyImage] = []
        for index in range(batch):
            data = self._render_placeholder(width, height, workflow_name, summary, index)
            filename = f"{prefix}_{_slug(workflow_name)}_{prompt_id}_{index:02d}.png"
            (output_dir / filename).write_bytes(data)
            result = ComfyImage(
                filename=filename,
                subfolder="",
                type="output",
                data=data,
                node_id=save_node,
                meta={"workflow": workflow_name, "mode": "mock", "params": summary},
            )
            result.save(save_path)
            _write_sidecar(result, workflow_name, summary, prompt_id)
            images.append(result)
        self._remembered = (prompt_id, [{"filename": i.filename, "node_id": save_node,
                                         "meta": i.meta} for i in images])
        _emit(on_event, ProgressEvent(type="executed", node=save_node, prompt_id=prompt_id))
        _emit(on_event, ProgressEvent(type="complete", fraction=1.0, prompt_id=prompt_id))
        return images

    def _answer_from_memory(
        self, workflow_name: str, save_dir: Optional[Union[str, os.PathLike]]
    ) -> List[ComfyImage]:
        """The files of the identical request before this one: nothing is drawn, and
        a file that was deleted meanwhile can't be fetched (KI-243)."""
        save_path = Path(save_dir) if save_dir is not None else _default_results_dir()
        self.calls.append({"action": "cached", "workflow": workflow_name})
        images: List[ComfyImage] = []
        for entry in self._remembered[1]:
            source = _mock_output_dir() / entry["filename"]
            if not source.is_file():
                raise ComfyError(RESULT_GONE_MSG)
            image = ComfyImage(filename=entry["filename"], type="output", data=source.read_bytes(),
                               node_id=entry["node_id"], meta=dict(entry["meta"]))
            image.save(save_path)
            images.append(image)
        return images

    def upload_image(
        self,
        path: Union[str, os.PathLike],
        *,
        subfolder: str = "",
        overwrite: bool = True,
        name: Optional[str] = None,
    ) -> UploadedImage:
        p = Path(path)
        if not p.is_file():
            raise ComfyFilesMissingError(f"input image not found: {p}")
        stored = name or p.name
        dest_dir = _mock_input_dir() / subfolder if subfolder else _mock_input_dir()
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest_dir / stored)
        self.uploads.append({"name": stored, "subfolder": subfolder})
        log.info("[mock comfyui] uploaded input image '%s' (subfolder=%r)", stored, subfolder)
        return UploadedImage(name=stored, subfolder=subfolder, type="input")

    def free_memory(self, *, unload_models: bool = True, free_memory: bool = True) -> None:
        self.freed += 1
        if free_memory:
            self._remembered = ("", [])  # ComfyUI forgets its results with its memory
        log.info("[mock comfyui] /free called (no real VRAM to free in mock mode)")

    def queue_status(self) -> Tuple[int, int]:
        return 0, 0  # the mock runs each prompt inside the call: never a queue

    def system_stats(self) -> dict:
        return {
            "system": {"comfyui_version": "mock", "os": os.name},
            "devices": [{"name": "mock-gpu", "type": "cuda", "vram_total": 16 * 1024**3}],
        }


def _slug(text: str) -> str:
    keep = [c if c.isalnum() or c in "-_" else "_" for c in text]
    return "".join(keep)[:48] or "workflow"


def _write_sidecar(
    image: ComfyImage, workflow_name: str, summary: Dict[str, Any], prompt_id: str
) -> None:
    if image.path is None:
        return
    sidecar = image.path.with_suffix(image.path.suffix + ".json")
    try:
        sidecar.write_text(
            json.dumps(
                {
                    "workflow": workflow_name,
                    "prompt_id": prompt_id,
                    "params": summary,
                    "size": list(image.size or ()),
                    "mode": "mock",
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    except OSError:  # pragma: no cover -- a sidecar failure must not break a run
        log.debug("mock sidecar write failed for %s", image.path, exc_info=True)


def _default_results_dir() -> Path:
    directory = config.COMFY_RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _mock_input_dir() -> Path:
    return config.SESSION_TMP_DIR / "comfy_mock_input"


def _mock_output_dir() -> Path:
    return config.SESSION_TMP_DIR / "comfy_mock_output"


# =============================================================================
# The app's own files in ComfyUI's folders (KI-003)
# =============================================================================
#
# ComfyUI keeps every uploaded image in its input/ folder and every result in
# output/ until someone deletes it, so face, room and garment photos and what
# was made from them outlived the session (design doc Appendix A: "wiped on
# exit"). The owner's rule (2026-12-12): delete only the files the app itself
# put there. Each run deletes its uploads and its results as soon as it has
# fetched the results; a sweep removes the app's leftovers (after a crash, or
# a failed run's partial output) on start, on stop and on a session wipe. Any
# other file in those folders is left alone.
#
# The app's files are known by name: every upload is stored as
# APP_UPLOAD_PREFIX plus a hash of its bytes (the same photo gets the same
# name, so ComfyUI's cache still hits when a job is re-run), and every bundled
# recipe's output node writes with a filename_prefix that starts with
# APP_FILE_PREFIX (a test checks every recipe). Mock mode uses stand-in
# folders under the session temp root and never touches a real ComfyUI.

APP_FILE_PREFIX = "offline_ai_"
APP_UPLOAD_PREFIX = APP_FILE_PREFIX + "in_"
_SAFE_SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")


def app_upload_name(path: Union[str, os.PathLike]) -> str:
    """The name an upload is stored under in ComfyUI's input/ folder: the
    app's prefix, the first 16 hex digits of the file's SHA-256 and its
    lower-cased extension."""
    p = Path(path)
    digest = hashlib.sha256()
    with open(p, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    suffix = p.suffix.lower()
    if not _SAFE_SUFFIX_RE.match(suffix):
        suffix = ""
    return f"{APP_UPLOAD_PREFIX}{digest.hexdigest()[:16]}{suffix}"


def comfy_file_dirs() -> Dict[str, Path]:
    """ComfyUI's folder for each file type the app writes: the portable's
    input/ and output/ when ComfyUI is real, the mock's stand-ins under the
    session temp root otherwise."""
    if config.component_mode("comfy") == "real":
        return {"input": Path(config.COMFY_INPUT_DIR), "output": Path(config.COMFY_OUTPUT_DIR)}
    return {"input": _mock_input_dir(), "output": _mock_output_dir()}


def give_outputs_their_own_names(workflow: Dict[str, dict]) -> str:
    """Add a piece of this run's own to every output node's `filename_prefix`
    ("offline_ai_upscale" -> "offline_ai_upscale_3f9a01c2"), in place. Returns it.

    ComfyUI answers a request it has just answered from its memory: it draws nothing
    and names the files of the first run, which the app has deleted by then (KI-003),
    so the second of two identical requests failed (KI-243). With a name of its own
    the output node has to write its file again. Everything before it still comes from
    ComfyUI's memory, so the repeat stays quick. The app's prefix stays in front: the
    sweep and the delete after a run know the files by it."""
    token = uuid.uuid4().hex[:8]
    for node in workflow.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        prefix = inputs.get("filename_prefix") if isinstance(inputs, dict) else None
        if isinstance(prefix, str) and prefix.strip():
            inputs["filename_prefix"] = f"{prefix.strip()}_{token}"
    return token


def _app_file(folder_type: str, subfolder: str, filename: str) -> Optional[Path]:
    """Where one of the app's own files is, or None when the name is not
    the app's, is not a plain file name, is a symlink, or would leave the
    folder. Only the folder part is resolved: resolving the name too would
    follow a symlink to its target, and the caller would then delete a file
    that is not the app's (KI-152)."""
    base = comfy_file_dirs().get(folder_type or "output")
    name = filename or ""
    if base is None or not name.startswith(APP_FILE_PREFIX) or Path(name).name != name:
        return None
    try:
        root = base.resolve()
        parent = (base / (subfolder or "")).resolve()
    except (OSError, RuntimeError):
        return None
    if parent != root and root not in parent.parents:
        return None
    target = parent / name
    if target.is_symlink():
        return None  # never the app's file, wherever it points
    return target


def _delete_app_file(path: Path) -> bool:
    """Securely delete one of the app's files (a symlink or a folder is
    never touched). True if it is gone."""
    if path.is_symlink() or not path.is_file():
        return False
    session.secure_delete_file(path)
    return not path.exists()


class _AppFiles:
    """Which of the app's ComfyUI files are in use. A run holds its uploads
    until it ends (two runs of the same photo share one name, so the file
    goes when the last one lets go). A sweep waits while any run is in
    flight, because a running job's results land in output/ under names only
    ComfyUI knows until the run ends; it runs when the last run ends."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._held: Dict[Tuple[str, str], int] = {}
        self._runs = 0
        self._sweep_pending = False

    def hold(self, subfolder: str, name: str) -> None:
        with self._lock:
            key = (subfolder or "", name)
            self._held[key] = self._held.get(key, 0) + 1

    def release(self, subfolder: str, name: str) -> None:
        with self._lock:
            key = (subfolder or "", name)
            left = self._held.get(key, 0) - 1
            if left > 0:
                self._held[key] = left
                return
            self._held.pop(key, None)
            path = _app_file("input", subfolder, name)
            if path is not None:
                _delete_app_file(path)

    def begin_run(self) -> None:
        with self._lock:
            self._runs += 1

    def end_run(self) -> None:
        with self._lock:
            self._runs = max(0, self._runs - 1)
            due = self._runs == 0 and self._sweep_pending
        if due:
            self.sweep("deferred until the last run ended")

    def runs_in_flight(self) -> int:
        with self._lock:
            return self._runs

    def sweep(self, reason: str, *, force: bool = False) -> int:
        """Delete every app file in ComfyUI's folders that no run holds.
        Deferred while a run is in flight, unless `force` (app stop: nothing
        will fetch those results any more)."""
        removed = 0
        with self._lock:
            if self._runs and not force:
                self._sweep_pending = True
                log.info("ComfyUI files: sweep (%s) deferred until %d run(s) end",
                         reason, self._runs)
                return 0
            self._sweep_pending = False
            for folder_type, base in comfy_file_dirs().items():
                if not base.is_dir():
                    continue
                for dirpath, _dirnames, filenames in os.walk(base):
                    rel = os.path.relpath(dirpath, base)
                    subfolder = "" if rel == "." else Path(rel).as_posix()
                    for name in filenames:
                        if not name.startswith(APP_FILE_PREFIX):
                            continue
                        if (folder_type == "input" and not force
                                and (subfolder, name) in self._held):
                            continue
                        path = _app_file(folder_type, subfolder, name)
                        if path is not None and _delete_app_file(path):
                            removed += 1
        log.info("ComfyUI files: sweep (%s) removed %d of the app's own file(s)",
                 reason, removed)
        return removed


_app_files = _AppFiles()


def release_upload(uploaded: UploadedImage) -> None:
    """Let go of an upload made with `upload_image`; its file leaves
    ComfyUI's input/ folder once no run holds it (KI-003). `run_workflow`
    releases its own uploads; a caller that uploads directly calls this in a
    `finally`."""
    _app_files.release(uploaded.subfolder, uploaded.name)


def sweep_app_files(reason: str, *, force: bool = False) -> int:
    """Delete the app's leftover files from ComfyUI's input/ and output/
    folders (app start and stop, session wipe). Other files stay. Returns
    how many were deleted (0 when deferred behind a running job)."""
    try:
        return _app_files.sweep(reason, force=force)
    except Exception:  # noqa: BLE001 -- a sweep must never break start, stop or a wipe
        log.exception("ComfyUI files: sweep (%s) failed", reason)
        return 0


# The suffix VHS_VideoCombine gives the copy of a clip it muxed with audio.
_VHS_AUDIO_SUFFIX = "-audio"


def _delete_run_outputs(images: Sequence[ComfyImage]) -> int:
    """Delete a finished run's results from ComfyUI's output/ folder, with
    the files ComfyUI wrote beside each one under the same name (VHS writes
    a first-frame PNG and an `-audio` copy beside its clip). The bytes are
    already in memory and saved in the session folder."""
    removed = 0
    for image in images:
        path = _app_file(image.type or "output", image.subfolder, image.filename)
        if path is None:
            continue
        stem = path.stem
        # With audio, VHS writes `<name>.mp4` (video only) and `<name>.png`, then
        # muxes `<name>-audio.mp4` and reports that one: match its siblings by
        # `<name>`, or the first two stay behind (KI-155).
        if stem.endswith(_VHS_AUDIO_SUFFIX):
            stem = stem[: -len(_VHS_AUDIO_SUFFIX)]
        try:
            siblings = [p for p in path.parent.iterdir()
                        if p.name.startswith(stem) and p.name[len(stem):][:1] in (".", "-")]
        except OSError:
            continue
        for sibling in siblings:
            if _delete_app_file(sibling):
                removed += 1
    return removed


# =============================================================================
# ComfyUIManager -- the process manager + the Model Manager `comfyui` backend
# =============================================================================


# KI-157: how often `ComfyUIManager.wait_until_freed` asks ComfyUI again.
_FREE_WAIT_POLL_S = 0.25
# ComfyUI has freed the card once it holds less than half of what it held, or less than
# this. Its cache alone shrinks by some 0.2 GB after any prompt (KI-176).
_FREE_WAIT_EMPTY_BYTES = 500_000_000


class ComfyUIManager:
    """Owns the ComfyUI portable subprocess and IS the Model Manager's
    `comfyui` backend (load / free_memory / is_running from the
    `model_manager.ComfyUIBackend` protocol) plus start / stop / kill.

    Lazy-load: the Model Manager calls `load()` when an image/video model is
    acquired -> `start()` spawns ComfyUI headless (if not already up) and waits
    for `/system_stats`. Release: `free_memory()` POSTs `/free` (unload models
    + soft cache clear) -- the process stays WARM between products (starting
    ComfyUI is expensive; the design keeps it resident and just frees VRAM). A
    FULL stop (`stop()`/`kill()`) kills the process and happens on app
    shutdown (`comfy_driver.shutdown()`).

    If a ComfyUI that this manager neither spawned nor adopted already
    answers on the port (started by hand, or left over from an app run that
    crashed), `start()` uses it instead of spawning a second copy that would
    only die on the port clash (KI-114). Such an OUTSIDE ComfyUI is never
    stopped or killed here, and `is_running()` re-checks that it still
    answers, so if it goes away the next `load()` starts the app's own.

    `popen_factory`, `health_check`, `sleep`, and `clock` are injectable so the
    pytest suite drives startup/readiness/stop without a real binary
    (mirrors `vlm.LlamaServerManager`).
    """

    def __init__(
        self,
        *,
        python_exe: Optional[Path] = None,
        main_script: Optional[Path] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        startup_timeout_s: Optional[float] = None,
        log_path: Optional[Path] = None,
        extra_args: Optional[Sequence[str]] = None,
        disable_auto_launch: Optional[bool] = None,
        client: Optional[ComfyClient] = None,
        client_id: Optional[str] = None,
        popen_factory: Optional[Callable[..., Any]] = None,
        health_check: Optional[Callable[[str], bool]] = None,
        http_transport: Optional[httpx.BaseTransport] = None,
        ws_factory: Optional[Callable[[str], Any]] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        pid_file: Optional[Path] = None,
    ) -> None:
        self.python_exe = Path(python_exe) if python_exe is not None else config.COMFY_PYTHON_EXE
        # Dev mode only: where the spawned process is recorded so the backend
        # worker after a reload adopts it (backend/dev_mode.py). None = off.
        if pid_file is not None:
            self.pid_file: Optional[Path] = Path(pid_file)
        else:
            self.pid_file = config.COMFY_PID_FILE if config.DEV_RELOAD else None
        self.main_script = Path(main_script) if main_script is not None else config.COMFY_MAIN_SCRIPT
        self.host = host if host is not None else config.COMFY_HOST
        self.port = port if port is not None else config.COMFY_PORT
        self.startup_timeout_s = (
            startup_timeout_s if startup_timeout_s is not None else config.COMFY_STARTUP_TIMEOUT_S
        )
        self.log_path = Path(log_path) if log_path is not None else config.COMFY_LOG
        self.extra_args = tuple(extra_args) if extra_args is not None else config.COMFY_EXTRA_ARGS
        self.disable_auto_launch = (
            config.COMFY_DISABLE_AUTO_LAUNCH if disable_auto_launch is None else disable_auto_launch
        )
        self._client_id = client_id or uuid.uuid4().hex
        self._http_transport = http_transport
        self._ws_factory = ws_factory
        self._client = client
        self._popen = popen_factory if popen_factory is not None else subprocess.Popen
        self._health_check = health_check if health_check is not None else _http_health_check
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.RLock()
        self._process: Optional[Any] = None
        # True while using a ComfyUI that answers on the port but that this
        # manager did not spawn or adopt (KI-114): no process handle, never
        # stopped here.
        self._outside = False
        self._log_file: Optional[Any] = None
        # KI-157, KI-178: what ComfyUI held when /free went out (torch_vram_total,
        # bytes) and how many prompts it had been sent by then; None when nothing
        # is pending. See wait_until_freed().
        self._free_pending: Optional[Tuple[int, int]] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def client(self) -> ComfyClient:
        """The HTTP+WS client bound to this server (lazy)."""
        with self._lock:
            if self._client is None:
                self._client = ComfyClient(
                    self.base_url,
                    client_id=self._client_id,
                    http_transport=self._http_transport,
                    ws_factory=self._ws_factory,
                )
            return self._client

    # -- file checks (never download) -----------------------------------------

    def ensure_files(self) -> None:
        missing = [p for p in (self.python_exe, self.main_script) if not p.is_file()]
        if missing:
            lines = "\n".join(f"  - {p}" for p in missing)
            raise ComfyFilesMissingError(
                f"cannot start ComfyUI -- required file(s) missing:\n{lines}\n"
                f"No download is attempted (this machine may be offline). Unpack "
                f"the ComfyUI portable into {config.COMFYUI_DIR} and install the "
                f"custom nodes per docs/COMFYUI_CUSTOM_NODES.md, then copy over "
                f"the model files (scripts/download_all.py on the dev machine)."
            )

    # -- command line ----------------------------------------------------------

    def build_command(self, spec: Optional[ModelSpec] = None) -> List[str]:
        command = [
            str(self.python_exe),
            "-s",  # ignore user site-packages (portable convention)
            str(self.main_script),
            "--listen", self.host,
            "--port", str(self.port),
        ]
        if self.disable_auto_launch:
            command.append("--disable-auto-launch")
        command.append("--dont-print-server")
        if os.name == "nt":
            command.append("--windows-standalone-build")
        command.extend(self.extra_args)
        return command

    def child_env(self) -> Optional[Dict[str, str]]:
        """The environment ComfyUI is started with, or None to inherit the app's.

        KI-153: ReActor's onnxruntime-gpu loads CUDA 13's libraries by name
        (`libcublas.so.13`, `libcudart.so.13`, `libcurand.so.10`, cuDNN 9). On
        Linux they are pip wheels in ComfyUI's venv (`site-packages/nvidia/*/lib`;
        `setup_comfyui_linux.sh` adds curand), which the loader doesn't search,
        so onnxruntime fell back to the CPU without a word. Those folders go in
        front of `LD_LIBRARY_PATH`. Nothing changes on Windows, or for a venv
        without them."""
        dirs = venv_cuda_lib_dirs(self.python_exe)
        if not dirs:
            return None
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p])
        return env

    # -- ComfyUIBackend protocol (Model Manager drives these) -----------------

    def load(self, spec: Optional[ModelSpec] = None) -> None:
        """Model Manager lazy-load: ensure the ComfyUI process is running.
        ComfyUI loads the actual model weights when a workflow runs, so this
        just starts the engine (readiness awaited inside)."""
        if not self.is_running():
            self.start(spec)
        else:
            log.info("ComfyUI already running on %s -- '%s' reuses it",
                     self.base_url, getattr(spec, "key", "?"))

    def free_memory(self) -> None:
        """Release path (Model Manager release_all / product switch / idle):
        POST `/free`. Safe when ComfyUI is not running. Does NOT stop the
        process -- ComfyUI is kept warm; a full stop is `stop()`/`kill()`.

        KI-157: ComfyUI only sets a flag on `/free` and applies it once the
        prompt it is running ends (an interrupted FLUX step can take ~10 s).
        KI-178: even an idle ComfyUI takes a few seconds to unload FLUX. So what
        it holds when `/free` goes out is noted, and the next load outside
        ComfyUI waits for it to drop (`wait_until_freed`)."""
        held = self._vram_to_free()
        self.client.free_memory()
        if held is not None:
            with self._lock:
                self._free_pending = (held, self.client.submitted)
            log.info("ComfyUI /free sent with %.2f GB held: the next load outside "
                     "ComfyUI waits for it to free the card", held / 1e9)

    def wait_until_freed(self, *, before: str = "the next load",
                         limit_s: Optional[float] = None) -> float:
        """Before a load outside ComfyUI (the owner's decision G, 2026-12-15):
        if `/free` went out while it held a model, wait until ComfyUI is idle (its
        queue empty, nothing running) and its VRAM has dropped well below what it
        held then, up to `config.COMFY_FREE_WAIT_S` (30 s). Then return, whatever
        happened: the caller loads anyway, and the existing out-of-memory
        handling deals with the rest. No wait when nothing is pending (`/free`
        found ComfyUI idle and empty, or mock mode) or ComfyUI isn't running. Logs how long
        it waited; returns the seconds waited."""
        with self._lock:
            pending, self._free_pending = self._free_pending, None
        if pending is None:
            return 0.0
        held, submitted = pending
        if self.client.submitted != submitted:
            return 0.0  # a newer job has loaded its own models since: nothing to wait for
        limit = config.COMFY_FREE_WAIT_S if limit_s is None else float(limit_s)
        if limit <= 0 or not self.is_running():
            return 0.0
        start = self._clock()
        while True:
            try:
                running, waiting = self.client.queue_status()
                vram = self._torch_vram_bytes()
            except Exception as exc:  # noqa: BLE001 -- ComfyUI went away: nothing to wait for
                waited = self._clock() - start
                log.warning("waited %.1f s for ComfyUI to free the card before %s; it no "
                            "longer answers (%s): going ahead", waited, before, exc)
                return waited
            waited = self._clock() - start
            if not running and not waiting and vram < max(held / 2, _FREE_WAIT_EMPTY_BYTES):
                log.info("waited %.1f s for ComfyUI to free the card before %s (its VRAM "
                         "%.2f -> %.2f GB)", waited, before, held / 1e9, vram / 1e9)
                return waited
            if waited >= limit:
                log.warning("waited %.1f s (the limit, OFFLINE_AI_COMFY_FREE_WAIT_S) for "
                            "ComfyUI to free the card before %s: %d prompt(s) running, %d "
                            "waiting, %.2f GB held (%.2f GB at /free); going ahead",
                            waited, before, running, waiting, vram / 1e9, held / 1e9)
                return waited
            self._sleep(min(_FREE_WAIT_POLL_S, limit - waited))

    def _vram_to_free(self) -> Optional[int]:
        """ComfyUI's VRAM (bytes) if a prompt runs or waits, or a model is loaded;
        else None (also when ComfyUI isn't running or can't say)."""
        if not self.is_running():
            return None
        try:
            running, waiting = self.client.queue_status()
            vram = self._torch_vram_bytes()
            return vram if running or waiting or vram > _FREE_WAIT_EMPTY_BYTES else None
        except Exception as exc:  # noqa: BLE001 -- best effort: no wait then
            log.debug("could not read ComfyUI's state before /free: %s", exc)
            return None

    def _torch_vram_bytes(self) -> int:
        """What ComfyUI's torch holds on its first device (`/system_stats`)."""
        devices = self.client.system_stats().get("devices") or []
        return int(devices[0].get("torch_vram_total") or 0) if devices else 0

    def is_running(self) -> bool:
        with self._lock:
            if self._process is not None:
                return self._process.poll() is None
            if self._outside:
                if self._health_check(self.base_url):
                    return True
                log.warning("the ComfyUI on %s that this app did not start no longer "
                            "answers -- the next load starts the app's own", self.base_url)
                self._outside = False
            return False

    # -- lifecycle -------------------------------------------------------------

    def start(self, spec: Optional[ModelSpec] = None) -> None:
        """Spawn ComfyUI headless and block until `/system_stats` is ready (or
        raise `ComfyServerStartupError`). Idempotent while running. Before
        spawning, a ComfyUI recorded in the dev-mode pid file is adopted, and
        failing that one that already answers on the port is used as is
        (KI-114)."""
        with self._lock:
            if self.is_running():
                log.info("ComfyUI already running on %s -- reusing", self.base_url)
                return
            self.ensure_files()
            command = self.build_command(spec)
            if self.pid_file is not None and self._adopt(command):
                return
            if self._health_check(self.base_url):
                # Something already serves ComfyUI here. A copy spawned now
                # would load every node pack and open a CUDA context only to
                # exit on "port already in use" (KI-114): use this one instead.
                self._outside = True
                log.warning("ComfyUI already answers on %s but this app did not start it -- "
                            "using it as is (its command line and log are not the app's, "
                            "and it is left running at shutdown)", self.base_url)
                return
            log.info("starting ComfyUI: %s", " ".join(command))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "ab")
            popen_kwargs: Dict[str, Any] = dict(
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                cwd=str(self.main_script.parent) if self.main_script.parent.is_dir() else None,
            )
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            env = self.child_env()
            if env is not None:
                popen_kwargs["env"] = env
                log.info("ComfyUI's loader path starts with its venv's CUDA libraries: %s",
                         env["LD_LIBRARY_PATH"].split(os.pathsep)[0])
            try:
                self._process = self._popen(command, **popen_kwargs)
            except OSError as exc:
                self._close_log()
                raise ComfyServerStartupError(
                    f"failed to spawn ComfyUI ({self.python_exe} {self.main_script}): {exc}"
                ) from exc
            if self.pid_file is not None:
                from backend import dev_mode

                dev_mode.write_pid_file(self.pid_file, self._process.pid, command)
            try:
                self._wait_ready()
            except ComfyServerStartupError:
                self.kill()
                raise
            log.info("ComfyUI ready on %s", self.base_url)

    def _adopt(self, command: List[str]) -> bool:
        """Dev mode: reuse the ComfyUI an earlier backend worker started, if its
        pid file names a live process running exactly `command`. One running
        an older command line (a ComfyUI setting changed) is stopped instead,
        and the caller spawns a fresh one. True iff adopted and ready."""
        from backend import dev_mode

        proc, recorded = dev_mode.find_recorded_process(self.pid_file)
        if proc is None:
            return False
        self._process = proc
        if recorded != command:
            log.info("ComfyUI pid %s runs an older command line -- restarting it", proc.pid)
            self.kill()
            return False
        log.info("adopting ComfyUI pid %s, started before the last reload", proc.pid)
        try:
            self._wait_ready()  # it may still be starting up
        except ComfyServerStartupError:
            self.kill()
            raise
        log.info("ComfyUI ready on %s (adopted)", self.base_url)
        return True

    def _forget_pid_file(self, pid: Optional[int]) -> None:
        if self.pid_file is not None:
            from backend import dev_mode

            dev_mode.remove_pid_file(self.pid_file, pid)

    def _wait_ready(self) -> None:
        deadline = self._clock() + self.startup_timeout_s
        while True:
            exit_code = self._process.poll()
            if exit_code is not None:
                raise ComfyServerStartupError(
                    f"ComfyUI exited with code {exit_code} during startup. Last "
                    f"log lines ({self.log_path}):\n{self._log_tail()}"
                )
            if self._health_check(self.base_url):
                return
            if self._clock() >= deadline:
                raise ComfyServerStartupError(
                    f"ComfyUI did not become ready within {self.startup_timeout_s:.0f}s "
                    f"(cold custom-node load can be slow -- raise "
                    f"OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S if the machine is just "
                    f"slow). Last log lines ({self.log_path}):\n{self._log_tail()}"
                )
            self._sleep(0.5)

    def stop(self, timeout_s: float) -> None:
        """Graceful full stop: terminate then wait. Raises `BackendStopTimeout`
        if the process outlives `timeout_s` (the caller then `kill()`s)."""
        with self._lock:
            if self._process is None:
                if self._outside:
                    log.info("leaving the ComfyUI on %s running: this app did not start it",
                             self.base_url)
                    self._outside = False
                return
            log.info("stopping ComfyUI (pid %s)", getattr(self._process, "pid", "?"))
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise BackendStopTimeout(
                    f"ComfyUI still alive {timeout_s:.0f}s after terminate()"
                ) from exc
            self._forget_pid_file(getattr(self._process, "pid", None))
            self._process = None
            self._close_log()
            log.info("ComfyUI stopped")

    def restart_after_stall(self, stop_timeout_s: float = 10.0) -> Optional[bool]:
        """KI-160: restart the ComfyUI this app started, after a prompt stalled
        in its queue, so the next job works. True when restarted; False when it
        was started outside the app (KI-114), which is never stopped; None when
        the restart itself failed. Nothing here retries the job."""
        with self._lock:
            if self._outside:
                log.warning("a prompt stalled on the ComfyUI on %s, which this app did not "
                            "start: leaving it running; it needs a restart by hand",
                            self.base_url)
                return False
            log.warning("restarting ComfyUI after a stalled prompt (KI-160)")
            try:
                try:
                    self.stop(timeout_s=stop_timeout_s)
                except BackendStopTimeout:
                    self.kill()
                self.start()
            except ComfyError as exc:
                log.error("ComfyUI did not come back after the stall: %s", exc)
                return None
            log.info("ComfyUI restarted after the stall; the next job can run")
            return True

    def kill(self) -> None:
        """Hard-kill. Safe at any time, even with nothing running. An outside
        ComfyUI (KI-114) is only forgotten, never killed."""
        with self._lock:
            if self._process is None:
                self._outside = False
                self._close_log()
                return
            log.warning("hard-killing ComfyUI (pid %s)", getattr(self._process, "pid", "?"))
            try:
                self._process.kill()
                self._process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                log.exception("ComfyUI hard kill failed")
            self._forget_pid_file(getattr(self._process, "pid", None))
            self._process = None
            self._close_log()

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_file = None

    def _log_tail(self, lines: int = 20) -> str:
        try:
            text = self.log_path.read_text(errors="replace")
        except OSError:
            return "(no log file)"
        return "\n".join(text.splitlines()[-lines:]) or "(log empty)"


def venv_cuda_lib_dirs(python_exe: Path) -> List[str]:
    """The `nvidia/*/lib` folders of the venv `python_exe` belongs to (KI-153),
    sorted, `cu13` first; [] on Windows or when there are none. The venv is
    the folder above `bin/`, taken without resolving `bin/python`, which is a
    link to the base interpreter."""
    if os.name == "nt":
        return []
    venv = Path(python_exe).absolute().parent.parent  # ComfyUI runs from its own folder
    dirs = sorted(str(p) for p in venv.glob("lib/python3*/site-packages/nvidia/*/lib") if p.is_dir())
    return sorted(dirs, key=lambda d: Path(d).parent.name != "cu13")


def _http_health_check(base_url: str) -> bool:
    """ComfyUI readiness: GET /system_stats -> 200 once the server is up."""
    try:
        return httpx.get(f"{base_url}/system_stats", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


# =============================================================================
# The high-level entry points (run_workflow, fallback, upload) + singletons
# =============================================================================

_manager: Optional[ComfyUIManager] = None
_mock_client: Optional[MockComfyClient] = None
_singleton_guard = threading.Lock()


def get_manager() -> ComfyUIManager:
    """The app-wide ComfyUIManager. `model_manager` registers this as its
    `comfyui` backend when `component_mode('comfy') == 'real'`."""
    global _manager
    with _singleton_guard:
        if _manager is None:
            _manager = ComfyUIManager()
        return _manager


def get_client() -> Union[ComfyClient, MockComfyClient]:
    """The client `run_workflow` talks to by default: the real manager's
    HTTP+WS client in real mode, else the sandbox `MockComfyClient`."""
    global _mock_client
    if config.component_mode("comfy") == "real":
        return get_manager().client
    with _singleton_guard:
        if _mock_client is None:
            _mock_client = MockComfyClient()
        return _mock_client


def _load_workflow_arg(
    workflow: Union[str, os.PathLike, Dict[str, dict]], workflow_name: Optional[str]
) -> Tuple[Dict[str, dict], str]:
    if isinstance(workflow, dict):
        return copy.deepcopy(workflow), workflow_name or "inline-workflow"
    path = Path(workflow)
    return load_workflow(path), workflow_name or path.stem


def _append_injection(params: Any, selector: Union[str, int], inputs: dict) -> List[dict]:
    normalized = _normalize_params(params)
    normalized.append({"node": str(selector), "inputs": dict(inputs)})
    return normalized


def _recover_from_stall(exc: ComfyStalledError, active_client: Any) -> None:
    """KI-160: log the stall, restart the app's own ComfyUI (never an outside
    one, KI-114), and set the plain message the job fails with. The job itself
    is not retried."""
    log.error("ComfyUI stalled: %s", exc.detail)
    manager = _manager
    if manager is not None and active_client is manager._client:
        restarted = manager.restart_after_stall()
    else:
        restarted = False  # a client the app doesn't manage: never touch it
    message = {True: STALL_MSG_RESTARTED, False: STALL_MSG_OUTSIDE}.get(
        restarted, STALL_MSG_RESTART_FAILED)
    exc.set_outcome(message, restarted)


def run_workflow(
    workflow: Union[str, os.PathLike, Dict[str, dict]],
    params: Any = None,
    *,
    input_images: Optional[Dict[Union[str, int], Union[str, os.PathLike]]] = None,
    client: Optional[Union[ComfyClient, MockComfyClient]] = None,
    job: Optional[ComfyJob] = None,
    on_progress: Optional[Callable[[ProgressEvent], None]] = None,
    save_dir: Optional[Union[str, os.PathLike]] = None,
    timeout_s: Optional[float] = None,
    strict_models: Optional[bool] = None,
    extra_known_models: Optional[Sequence[str]] = None,
    workflow_name: Optional[str] = None,
) -> List[ComfyImage]:
    """Run a saved API-format workflow and return its output images.

    Steps: load the recipe (path or inline dict) -> upload any `input_images`
    and inject their names -> inject `params` (addressing nodes by id/title) ->
    validate -> submit + track over the WebSocket (progress -> `on_progress`
    and/or the pollable `job`) -> fetch the result images.

    `params` addresses nodes by id or `_meta.title` (see `inject_params`).
    `input_images` is `{node_selector: local_path}` -- each is uploaded via
    `upload_image` and its returned name injected into that node's `image`
    widget. `extra_known_models` names filenames this call's loader nodes may
    reference that are legitimately NOT in the static offline-bundle manifest
    -- e.g. a user-selected Custom-Subject LoRA (Task 2.8) whose presence the
    caller already verified on disk -- so mock-mode strict validation doesn't
    reject a dynamic-but-real filename (see `known_model_files`). Node errors
    and OOM propagate as typed `ComfyError` subclasses; OOM is
    `ComfyOutOfMemoryError` (use `run_workflow_with_fallback`).
    """
    active_client = client if client is not None else get_client()
    wf: Dict[str, dict] = {}
    main: set = set()

    def handle(event: ProgressEvent) -> None:
        if event.type == "progress" and event.node is not None:
            event.node_type = str(wf.get(str(event.node), {}).get("class_type", ""))
            event.main = str(event.node) in main
        _apply_event_to_job(job, event)
        if on_progress is not None:
            on_progress(event)

    # The ENTIRE body is guarded so a `ComfyError` from ANY stage -- the
    # pre-flight upload / inject / validate as well as execution -- marks the
    # pollable job failed. Otherwise a bad selector or an unknown model file
    # would leave the job stuck at PENDING and the frontend poll would hang.
    if job is not None:
        job.mark_running()
    uploads: List[UploadedImage] = []
    _app_files.begin_run()
    try:
        wf, name = _load_workflow_arg(workflow, workflow_name)
        if input_images:
            for selector, local_path in input_images.items():
                uploaded = upload_image(local_path, client=active_client)
                uploads.append(uploaded)
                params = _append_injection(params, selector, {"image": uploaded.name})
        wf = inject_params(wf, params)
        validate_workflow(wf, strict_models=strict_models, extra_known_models=extra_known_models)
        main = main_nodes(wf)
        give_outputs_their_own_names(wf)  # KI-243: never answered with a deleted file
        save_target = Path(save_dir) if save_dir is not None else _default_results_dir()
        log.info("running ComfyUI workflow '%s' (%d node(s), client=%s)",
                 name, len(wf), type(active_client).__name__)
        images = active_client.execute_workflow(
            wf,
            workflow_name=name,
            on_event=handle,
            save_dir=save_target,
            timeout_s=timeout_s,
        )
        _delete_run_outputs(images)  # KI-003: the results are in memory and saved
    except ComfyError as exc:
        if isinstance(exc, ComfyStalledError):
            _recover_from_stall(exc, active_client)
        if job is not None:
            job.fail(str(exc), error_type=type(exc).__name__)
        log.warning("ComfyUI workflow failed: %s: %s", type(exc).__name__, exc)
        raise
    finally:
        for uploaded in uploads:
            release_upload(uploaded)
        _app_files.end_run()
    if job is not None:
        job.complete(images)
    log.info("ComfyUI workflow '%s' produced %d image(s)", name, len(images))
    return images


def run_workflow_with_fallback(
    primary: Union[str, os.PathLike, Dict[str, dict]],
    fallback: Union[str, os.PathLike, Dict[str, dict]],
    params: Any = None,
    *,
    on_downgrade: Optional[Callable[[ComfyOutOfMemoryError], None]] = None,
    job: Optional[ComfyJob] = None,
    **run_kwargs: Any,
) -> Tuple[List[ComfyImage], str]:
    """The documented OOM fallback hook (design doc §4.3): run `primary`; on
    `ComfyOutOfMemoryError`, log the downgrade, invoke `on_downgrade`, and
    retry once with the lighter `fallback` variant. Returns
    `(images, "primary" | "fallback")`. Non-OOM errors propagate unchanged."""
    try:
        images = run_workflow(primary, params, job=job, **run_kwargs)
        return images, "primary"
    except ComfyOutOfMemoryError as exc:
        log.warning(
            "ComfyUI OOM on the primary workflow -- downgrading to the lighter "
            "variant (%s). Reason: %s",
            getattr(fallback, "name", fallback),
            exc,
        )
        if on_downgrade is not None:
            try:
                on_downgrade(exc)
            except Exception:  # noqa: BLE001 -- the hook must not mask the retry
                log.exception("on_downgrade hook raised (continuing with fallback)")
        if job is not None:
            job.mark_running()  # reset from the transient failed state
        images = run_workflow(fallback, params, job=job, **run_kwargs)
        return images, "fallback"


def upload_image(
    path: Union[str, os.PathLike],
    *,
    subfolder: str = "",
    overwrite: bool = True,
    client: Optional[Union[ComfyClient, MockComfyClient]] = None,
) -> UploadedImage:
    """Upload an input image to ComfyUI (`/upload/image`) so a LoadImage node
    can reference it by the returned `name`. Task item (3).

    The file is stored under the app's own name (`app_upload_name`) and held
    until `release_upload()`, which deletes it from ComfyUI's input/ folder
    once nothing holds it (KI-003). `run_workflow` releases its own uploads;
    a caller that uploads directly must release in a `finally`."""
    active_client = client if client is not None else get_client()
    p = Path(path)
    if not p.is_file():
        raise ComfyFilesMissingError(f"input image not found: {p}")
    name = app_upload_name(p)
    _app_files.hold(subfolder, name)
    try:
        uploaded = active_client.upload_image(
            p, subfolder=subfolder, overwrite=overwrite, name=name
        )
    except BaseException:
        _app_files.release(subfolder, name)
        raise
    if (uploaded.subfolder or "", uploaded.name) != (subfolder or "", name):
        # ComfyUI stored it under another name: hold that one instead.
        _app_files.hold(uploaded.subfolder, uploaded.name)
        _app_files.release(subfolder, name)
    return uploaded


# -- pollable worker-thread submission (async progress interface) ------------

_job_threads: Dict[str, threading.Thread] = {}
_job_threads_lock = threading.Lock()


def submit_workflow_job(
    workflow: Union[str, os.PathLike, Dict[str, dict]],
    params: Any = None,
    *,
    workflow_name: Optional[str] = None,
    **run_kwargs: Any,
) -> ComfyJob:
    """Run a workflow in a background daemon thread and return its pollable
    `ComfyJob` (registered in `get_registry()`; poll `GET /api/comfy/job/{id}`).
    This is the async progress interface Phase-2 product endpoints use so a
    `POST /generate` returns a job id immediately and the frontend polls it."""
    registry = get_registry()
    if isinstance(workflow, dict):
        name = workflow_name or "inline-workflow"
    else:
        name = workflow_name or Path(workflow).stem
    job = registry.create(name)

    def worker() -> None:
        try:
            run_workflow(workflow, params, job=job, workflow_name=name, **run_kwargs)
        except ComfyError as exc:
            log.info("comfy job %s ended in error: %s", job.id, exc)
        except Exception as exc:  # noqa: BLE001 -- never let the worker die silently
            log.exception("comfy job %s crashed", job.id)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}", error_type=type(exc).__name__)
        finally:
            with _job_threads_lock:
                _job_threads.pop(job.id, None)

    thread = threading.Thread(target=worker, name=f"comfy-{job.id}", daemon=True)
    with _job_threads_lock:
        _job_threads[job.id] = thread
    thread.start()
    return job


def join_job(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a submitted job's worker thread (test/demo helper). True if
    done (or never tracked), False if still running after `timeout`."""
    with _job_threads_lock:
        thread = _job_threads.get(job_id)
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


def shutdown() -> None:
    """Full-stop the ComfyUI process on app shutdown (lifespan). Graceful stop
    with a hard-kill fallback; a no-op in mock mode (nothing was started)."""
    global _manager
    with _singleton_guard:
        manager = _manager
    if manager is None or not manager.is_running():
        return
    try:  # stop() logs whether it stops ComfyUI or leaves an outside one running (KI-114)
        manager.stop(timeout_s=GRACEFUL_STOP_TIMEOUT_S)
    except Exception:  # noqa: BLE001 -- shutdown must always finish
        log.warning("graceful ComfyUI stop failed -- hard-killing")
        manager.kill()


# =============================================================================
# FastAPI router -- the per-job poll surface the frontend reads (task item 5)
# =============================================================================

from fastapi import APIRouter, HTTPException  # noqa: E402 -- kept with its route defs

router = APIRouter(prefix="/api/comfy", tags=["comfy"])


@router.get("/job/{job_id}")
def get_comfy_job(job_id: str) -> dict:
    """Poll one image/video job's live progress (frontend progress bar)."""
    job = get_registry().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no comfy job '{job_id}'")
    return job.to_public()


@router.get("/jobs")
def list_comfy_jobs() -> dict:
    """All tracked jobs this session (introspection / dashboards)."""
    return {"jobs": get_registry().public_all()}
