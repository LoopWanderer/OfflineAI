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
#   COMFY_REF      ComfyUI git ref (default: latest master)
#   NODES          space-separated subset of node folder names to install
#                  (default: all in NODE_REPOS below)
#   UPDATE=1       git pull existing clones
#
# Local fixes for upstream packs live in scripts/patches/<node>-*.patch and are
# applied after cloning (skipped when already applied).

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
    [ComfyUI-PuLID-Flux]=https://github.com/balazik/ComfyUI-PuLID-Flux         # PulidFlux* loaders, ApplyPulidFlux
)
DEFAULT_NODES="ComfyUI-GGUF ComfyUI-MultiGPU ComfyUI-KJNodes comfyui_controlnet_aux ComfyUI_BiRefNet_ll ComfyUI-VideoHelperSuite x-flux-comfyui ComfyUI_IPAdapter_plus ComfyUI-ReActor ComfyUI-PuLID-Flux"
NODES="${NODES:-$DEFAULT_NODES}"

clone_or_update() {  # <dir> <url> [ref]
    local dir="$1" url="$2" ref="${3:-}"
    if [[ ! -d "$dir/.git" ]]; then
        git clone --depth 1 "$url" "$dir"
    elif [[ "${UPDATE:-0}" == 1 ]]; then
        # drop our local patches first so the pull can fast-forward; re-applied below
        compgen -G "$REPO_ROOT/scripts/patches/$(basename "$dir")-*.patch" >/dev/null && git -C "$dir" checkout -- .
        git -C "$dir" pull --ff-only
    fi
    if [[ -n "$ref" ]]; then
        git -C "$dir" fetch --depth 1 origin "$ref" && git -C "$dir" checkout --detach FETCH_HEAD
    fi
    echo "[setup_comfyui] $(basename "$dir") @ $(git -C "$dir" rev-parse --short HEAD)"
}

mkdir -p "$BASE"
clone_or_update "$COMFY" https://github.com/comfyanonymous/ComfyUI "${COMFY_REF:-}"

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
    clone_or_update "$COMFY/custom_nodes/$node" "$url"
    for patch in "$REPO_ROOT"/scripts/patches/"$node"-*.patch; do
        [[ -f "$patch" ]] || continue
        if git -C "$COMFY/custom_nodes/$node" apply --reverse --check "$patch" 2>/dev/null; then
            echo "[setup_comfyui] $node: $(basename "$patch") already applied"
        else
            git -C "$COMFY/custom_nodes/$node" apply "$patch"
            echo "[setup_comfyui] $node: applied $(basename "$patch")"
        fi
    done
    if [[ -f "$COMFY/custom_nodes/$node/requirements.txt" ]]; then
        "${PIP[@]}" -r "$COMFY/custom_nodes/$node/requirements.txt" \
            || echo "[setup_comfyui] WARNING: requirements for $node failed -- see docs/KNOWN_ISSUES.md"
    fi
done

# --- model folders the recipes reference ---------------------------------------
for d in unet diffusion_models clip text_encoders vae controlnet loras clip_vision \
         ipadapter xlabs/ipadapters upscale_models facerestore_models BiRefNet \
         insightface pulid; do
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
