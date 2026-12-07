#!/usr/bin/env bash
# localize_comfyui_venv.sh -- copy ComfyUI's venv from slow network storage to a
# local disk so ComfyUI starts fast (docs/KNOWN_ISSUES.md KI-086).
#
# Only useful on machines where the repo lives on a network volume (e.g. a
# RunPod /workspace): Python imports thousands of small files and each one is a
# network round-trip there. Measured on the bring-up pod: a cold `import torch`
# goes from 83 s to 14 s. The copy itself takes ~15 min for the 15 GB venv
# and has to be redone after every pod restart (local disk is wiped).
#
# Usage:
#   scripts/localize_comfyui_venv.sh [DEST]      # default DEST: /tmp/oa-local
#   export OFFLINE_AI_COMFY_PYTHON_EXE=DEST/venv/bin/python   # printed at the end
#   ./start_offline_ai.sh
#
# The copy is a plain venv copy: it still uses the same base interpreter
# (pyvenv.cfg `home`), so that interpreter must stay where it is.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
SRC="$REPO_ROOT/engines/comfyui/venv"
DEST="${1:-/tmp/oa-local}"

[[ -x "$SRC/bin/python" ]] || { echo "no ComfyUI venv at $SRC (run scripts/setup_comfyui_linux.sh)" >&2; exit 1; }
mkdir -p "$DEST"
if [[ -x "$DEST/venv/bin/python" && "${FORCE:-0}" != 1 ]]; then
    echo "[localize] $DEST/venv already exists (FORCE=1 to recopy)"
else
    echo "[localize] copying $SRC -> $DEST/venv (this takes a while on network storage) ..."
    rm -rf "$DEST/venv.partial"
    mkdir -p "$DEST/venv.partial"
    (cd "$SRC" && tar cf - .) | (cd "$DEST/venv.partial" && tar xf -)
    rm -rf "$DEST/venv"
    mv "$DEST/venv.partial" "$DEST/venv"
fi
"$DEST/venv/bin/python" -c "import sys; assert sys.prefix == '$DEST/venv', sys.prefix"
echo "[localize] done. Use it with:"
echo "  export OFFLINE_AI_COMFY_PYTHON_EXE=$DEST/venv/bin/python"
