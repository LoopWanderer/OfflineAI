#!/usr/bin/env bash
# setup_comfyui_linux.sh -- install ComfyUI + the custom nodes OFFLINE AI's
# image/video recipes need, on Linux (the Linux counterpart of unpacking the
# Windows "portable" build; docs/COMFYUI_CUSTOM_NODES.md, docs/INSTALL_LINUX.md).
#
# Layout it produces (what backend/config.py expects on Linux):
#   engines/comfyui/ComfyUI/            git checkout (main.py, custom_nodes/, models/)
#   engines/comfyui/venv/               ComfyUI's own Python venv (config.COMFY_PYTHON_EXE)
#
# Needs the network ONCE (dev/bring-up). Re-runnable: existing clones are kept
# (pass UPDATE=1 to fast-forward them), requirements are re-installed.
#
# Env:
#   PYTHON         interpreter for the venv (default: python3.12, else uv-managed 3.12)
#   COMFY_REF      ComfyUI git ref (default: COMFY_TESTED below, ComfyUI 0.47.0)
#   NODES          space-separated subset of node folder names to install
#                  (default: all in NODE_REPOS below)
#   LATEST=1       take upstream master for ComfyUI and every pack instead of the
#                  tested commits (untested: the patches and recipes may break)
#   UPDATE=1       git pull existing clones (with LATEST=1; otherwise the pins win)
#
# By default ComfyUI and every pack are checked out at the commits verified on
# real hardware (docs/COMFYUI_CUSTOM_NODES.md), so a new machine gets the same
# code the bring-up ran.
#
# Local fixes live in scripts/patches/: <node>-*.patch for a pack, core/ComfyUI-*.patch
# for ComfyUI itself. Each is applied after cloning (skipped when already applied).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
BASE="$REPO_ROOT/engines/comfyui"
COMFY="$BASE/ComfyUI"
VENV="$BASE/venv"

# folder name -> git repo. Each entry is the custom-node pack providing node
# types referenced by the recipes under backend/products/**/workflows/.
declare -A NODE_REPOS=(
    [ComfyUI-GGUF]=https://github.com/city96/ComfyUI-GGUF                     # UnetLoaderGGUF, CLIPLoaderGGUF
    [ComfyUI-MultiGPU]=https://github.com/pollockjj/ComfyUI-MultiGPU          # DualCLIPLoaderGGUFMultiGPU (T5 -> RAM)
    [ComfyUI-KJNodes]=https://github.com/kijai/ComfyUI-KJNodes                 # ImageConcanate
    [comfyui_controlnet_aux]=https://github.com/Fannovel16/comfyui_controlnet_aux  # AIO_Preprocessor
    [ComfyUI_BiRefNet_ll]=https://github.com/lldacing/ComfyUI_BiRefNet_ll      # LoadRembgByBiRefNetModel, RembgByBiRefNet
    [ComfyUI-VideoHelperSuite]=https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite  # VHS_VideoCombine / VHS_LoadVideo
    [x-flux-comfyui]=https://github.com/XLabs-AI/x-flux-comfyui               # ApplyFluxIPAdapter
    [ComfyUI_IPAdapter_plus]=https://github.com/cubiq/ComfyUI_IPAdapter_plus  # IPAdapterModelLoader (see docs/KNOWN_ISSUES.md)
    [ComfyUI-ReActor]=https://github.com/Gourieff/ComfyUI-ReActor              # ReActorFaceSwap, ReActorRestoreFace
)
# The commits verified on real hardware (bring-up pod, 2026-12-07 .. 2026-12-11;
# docs/COMFYUI_CUSTOM_NODES.md). Full hashes: GitHub serves them to a shallow fetch.
COMFY_TESTED=237920dcce5b5c100e91789f9058c486ceeb60cc                 # ComfyUI 0.47.0
declare -A NODE_TESTED=(
    [ComfyUI-GGUF]=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
    [ComfyUI-MultiGPU]=37a73feda5804045e4f39d8c640905d62a2169d1
    [ComfyUI-KJNodes]=a0fc6e47bdb6dd7419fcee52f711b378f67142d4
    [comfyui_controlnet_aux]=c2655d2970d810d8a3d71deed204cdf416b66132
    [ComfyUI_BiRefNet_ll]=5443a2aa16cfbd98bb2f7dcc8bdcb70439e08529
    [ComfyUI-VideoHelperSuite]=775ae691ecbab6a6d09a2c186f95d130cf8a10d3
    [x-flux-comfyui]=00328556efc9472410d903639dc9e68a8471f7ac
    [ComfyUI_IPAdapter_plus]=a0f451a5113cf9becb0847b92884cb10cbdec0ef
    [ComfyUI-ReActor]=a321171082deef0d3e59666921e30220e8c09297
)
if [[ "${LATEST:-0}" == 1 ]]; then
    COMFY_TESTED=""
    NODE_TESTED=()
    echo "[setup_comfyui] LATEST=1: upstream master, not the tested commits"
fi
DEFAULT_NODES="ComfyUI-GGUF ComfyUI-MultiGPU ComfyUI-KJNodes comfyui_controlnet_aux ComfyUI_BiRefNet_ll ComfyUI-VideoHelperSuite x-flux-comfyui ComfyUI_IPAdapter_plus ComfyUI-ReActor"
NODES="${NODES:-$DEFAULT_NODES}"

# The local patches of a checkout, one path per line: scripts/patches/core/ for
# ComfyUI itself, scripts/patches/<pack>-*.patch for a node pack.
local_patches() {  # <dir>
    if [[ "$1" == "$COMFY" ]]; then
        compgen -G "$REPO_ROOT/scripts/patches/core/ComfyUI-*.patch" || true
    else
        compgen -G "$REPO_ROOT/scripts/patches/$(basename "$1")-*.patch" || true
    fi
}

apply_local_patches() {  # <dir>
    local dir="$1" patch
    while IFS= read -r patch; do
        [[ -n "$patch" ]] || continue
        if git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
            echo "[setup_comfyui] $(basename "$dir"): $(basename "$patch") already applied"
        else
            git -C "$dir" apply "$patch"
            echo "[setup_comfyui] $(basename "$dir"): applied $(basename "$patch")"
        fi
    done < <(local_patches "$dir")
}

clone_or_update() {  # <dir> <url> [ref]
    local dir="$1" url="$2" ref="${3:-}"
    if [[ ! -d "$dir/.git" ]]; then
        git clone --depth 1 "$url" "$dir"
    fi
    # A pin (or UPDATE=1 without one: upstream's default branch). Fetch + detached
    # checkout rather than pull, so it works from a pinned (detached) clone too.
    if [[ -n "$ref" || "${UPDATE:-0}" == 1 ]]; then
        local want="${ref:-HEAD}"
        if [[ "$(git -C "$dir" rev-parse HEAD)" != "$want" ]]; then
            # drop our local patches first so the checkout can move; re-applied below
            if [[ -n "$(local_patches "$dir")" ]]; then
                git -C "$dir" checkout -- .
            fi
            git -C "$dir" fetch --depth 1 origin "$want" && git -C "$dir" checkout --detach FETCH_HEAD
        fi
    fi
    echo "[setup_comfyui] $(basename "$dir") @ $(git -C "$dir" rev-parse --short HEAD)"
}

mkdir -p "$BASE"
clone_or_update "$COMFY" https://github.com/comfyanonymous/ComfyUI "${COMFY_REF:-$COMFY_TESTED}"
apply_local_patches "$COMFY"   # KI-159

# --- venv -------------------------------------------------------------------
if [[ ! -x "$VENV/bin/python" ]]; then
    PY="${PYTHON:-}"
    if [[ -z "$PY" ]] && command -v python3.12 >/dev/null; then PY=python3.12; fi
    if [[ -n "$PY" ]]; then
        "$PY" -m venv "$VENV"
    elif command -v uv >/dev/null; then
        uv venv -p 3.12 "$VENV"
    else
        echo "[setup_comfyui] ERROR: need python3.12 or uv to create $VENV" >&2; exit 1
    fi
fi
VPY="$VENV/bin/python"
if command -v uv >/dev/null; then
    PIP=(uv pip install --python "$VPY")
else
    "$VPY" -m ensurepip -q 2>/dev/null || true
    PIP=("$VPY" -m pip install)
fi
echo "[setup_comfyui] venv: $("$VPY" --version)"

"${PIP[@]}" -r "$COMFY/requirements.txt"

# --- custom nodes -------------------------------------------------------------
for node in $NODES; do
    url="${NODE_REPOS[$node]:-}"
    [[ -n "$url" ]] || { echo "[setup_comfyui] unknown node '$node'" >&2; exit 1; }
    clone_or_update "$COMFY/custom_nodes/$node" "$url" "${NODE_TESTED[$node]:-}"
    apply_local_patches "$COMFY/custom_nodes/$node"
    if [[ -f "$COMFY/custom_nodes/$node/requirements.txt" ]]; then
        "${PIP[@]}" -r "$COMFY/custom_nodes/$node/requirements.txt" \
            || echo "[setup_comfyui] WARNING: requirements for $node failed -- see docs/KNOWN_ISSUES.md"
    fi
done

# --- ReActor on the GPU (KI-153) -------------------------------------------------
# onnxruntime-gpu (ReActor's face analysis and swapper) wants CUDA 13's
# libcurand.so.10, which torch's wheels don't bring; without it onnxruntime
# runs on the CPU without a word. The driver puts the venv's nvidia/*/lib
# folders on ComfyUI's LD_LIBRARY_PATH (comfy_driver.venv_cuda_lib_dirs).
CURAND_PIN="nvidia-curand==10.4.5.76"   # verified on machine 3, 2026-12-15
if [[ -d "$COMFY/custom_nodes/ComfyUI-ReActor" ]]; then
    "${PIP[@]}" "$CURAND_PIN"
fi

# --- not installed: the automatic try-on mask (KI-049, won't fix, 2026-12-15) ----
# pzc163/Comfyui-CatVTON's AutoMasker needs detectron2 + DensePose built from
# source, and detectron2 can't be compiled against this venv's torch (2.15 wants
# a C++20 compiler; Ubuntu 20.04's gcc 9.4 isn't one). The Try-On page offers
# only the painted mask, so nothing is installed for it here.

# --- model folders the recipes reference ---------------------------------------
for d in unet diffusion_models clip text_encoders vae controlnet loras clip_vision \
         ipadapter xlabs/ipadapters upscale_models facerestore_models BiRefNet \
         insightface; do
    mkdir -p "$COMFY/models/$d"
done

# --- the app's shared LoRA store, as an extra ComfyUI loras folder (KI-099) ----
# Trained/uploaded subject LoRAs and the staging style LoRAs are picked from
# backend/products/image_studio/loras by filename; ComfyUI only sees them through
# this file (docs/FLUXGYM_SETUP.md section 5). The path is relative to ComfyUI/.
if [[ ! -f "$COMFY/extra_model_paths.yaml" ]]; then
    cat > "$COMFY/extra_model_paths.yaml" <<'YAML'
# Written by scripts/setup_comfyui_linux.sh: the app's shared LoRA store.
offline_ai:
  loras: ../../../backend/products/image_studio/loras
YAML
    echo "[setup_comfyui] wrote extra_model_paths.yaml (app LoRA store)"
fi

echo "[setup_comfyui] done. Models: python scripts/download_comfy_models.py --list"
