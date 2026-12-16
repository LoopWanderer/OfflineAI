#!/usr/bin/env bash
# start_offline_ai.sh -- one-command launcher for OFFLINE AI on Linux.
#
# The Linux counterpart of start_offline_ai.bat: activates the local virtual
# environment, sets the offline runtime environment variables (mirroring
# backend/config.py's set_offline_env() so the app never reaches the
# network), makes the CUDA libraries that ship inside the pip wheels
# visible to faster-whisper/CTranslate2, starts uvicorn serving
# backend.main:app, and (with --open) opens the dashboard in a browser.
#
# Usage:
#   ./start_offline_ai.sh            # start on http://127.0.0.1:8000
#   ./start_offline_ai.sh --open     # ...and open the browser
#   ./start_offline_ai.sh --dev      # dev mode: edits show up in the running app
#
# Dev mode restarts the backend whenever a .py file under backend/ is saved
# (config.py included), refreshes open pages when the frontend changes or the
# backend restarts (CSS is swapped in place), and keeps ComfyUI running across
# those restarts. Stop it with Ctrl+C. See backend/dev_mode.py.
#
# Engine modes (default: everything mock) -- see docs/INSTALL_LINUX.md:
#   OFFLINE_AI_EXECUTION_MODE=real ./start_offline_ai.sh
#   OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh
#
# SECURITY: the app has no login. Keep it bound to 127.0.0.1; reach it from
# another machine through an SSH tunnel, never by binding 0.0.0.0 or a
# public proxy.

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

OPEN_BROWSER=0
DEV=0
for arg in "$@"; do
    case "$arg" in
        --open) OPEN_BROWSER=1 ;;
        --dev) DEV=1 ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        *) echo "[start_offline_ai] unknown argument: $arg" >&2; exit 2 ;;
    esac
done

if [[ ! -f env/bin/activate ]]; then
    echo "[start_offline_ai] Virtual environment not found at env/."
    echo "[start_offline_ai] Run scripts/install_offline.sh (offline bundle) or see docs/INSTALL_LINUX.md."
    exit 1
fi
# shellcheck disable=SC1091
source env/bin/activate

# Offline switches -- must match backend/config.py set_offline_env().
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/hf_home"
export TOKENIZERS_PARALLELISM=false
# Usage reports of onnxruntime, ultralytics and albumentations, off (KI-191).
export ORT_DISABLE_TELEMETRY=1
export YOLO_OFFLINE=true
export NO_ALBUMENTATIONS_UPDATE=1
export ALBUMENTATIONS_NO_TELEMETRY=1
# XTTS-v2's licence (CPML, non-commercial), accepted by the owner on 2026-12-15:
# without it coqui-tts asks on stdin at every load (KI-098).
export COQUI_TOS_AGREED=1

# CTranslate2 (faster-whisper) loads libcublas/libcudnn by name, and 4.9 wants
# CUDA 12's libcublas.so.12. torch's pip wheels bring CUDA 13 libraries
# (nvidia/*/lib), so the CUDA 12 copy comes from engines/llama_cpp/lib (below)
# or the CUDA 12.8 toolkit. Neither folder is on the loader path by default.
NV_LIBS="$(python - <<'PY' 2>/dev/null || true
import glob, os, site
dirs = []
for base in site.getsitepackages():
    dirs += sorted(glob.glob(os.path.join(base, "nvidia", "*", "lib")))
print(":".join(dirs))
PY
)"
# The CUDA runtime bundled next to llama-server by scripts/build_llama_cpp_linux.sh.
if [[ -d engines/llama_cpp/lib ]]; then
    NV_LIBS="$PWD/engines/llama_cpp/lib${NV_LIBS:+:$NV_LIBS}"
fi
if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="$NV_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# A cold ComfyUI start with every custom-node pack can take several minutes
# on slow disks (ReActor imports); the 180 s config default is too
# short there (docs/KNOWN_ISSUES.md KI-086).
export OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S="${OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S:-900}"

export OFFLINE_AI_HOST="${OFFLINE_AI_HOST:-127.0.0.1}"
export OFFLINE_AI_PORT="${OFFLINE_AI_PORT:-8000}"
URL="http://$OFFLINE_AI_HOST:$OFFLINE_AI_PORT/"

echo "[start_offline_ai] Mode: EXECUTION_MODE=${OFFLINE_AI_EXECUTION_MODE:-mock}${OFFLINE_AI_COMPONENT_MODES:+, overrides: $OFFLINE_AI_COMPONENT_MODES}"
echo "[start_offline_ai] Starting backend on $URL ..."

if [[ "$OPEN_BROWSER" == 1 ]]; then
    ( sleep 3; xdg-open "$URL" >/dev/null 2>&1 || true ) &
fi

UVICORN_ARGS=(backend.main:app --host "$OFFLINE_AI_HOST" --port "$OFFLINE_AI_PORT")
if [[ "$DEV" == 1 ]]; then
    export OFFLINE_AI_DEV_RELOAD=1
    # Watch only backend/ (*.py, uvicorn's default pattern): the frontend and
    # the workflow JSON are read per request, and the engines/ and model
    # folders must never trigger a restart. The short graceful-shutdown limit
    # keeps an open progress stream from holding up a reload.
    UVICORN_ARGS+=(--reload --reload-dir backend --timeout-graceful-shutdown 5)
    echo "[start_offline_ai] Dev mode: saving a file under backend/ restarts the backend;"
    echo "[start_offline_ai] open pages refresh themselves. Stop with Ctrl+C."
fi

exec uvicorn "${UVICORN_ARGS[@]}"
