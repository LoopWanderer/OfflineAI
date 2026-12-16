#!/usr/bin/env bash
# install_offline.sh -- create env/ and install every package from the local
# wheelhouse with NO network (the Linux counterpart of install_offline.bat).
#
# Prerequisites: Python 3.11 or 3.12 (x86_64) on PATH, and a wheelhouse/ built
# on a networked Linux machine with the SAME Python minor version
# (scripts/build_wheelhouse.sh). See docs/INSTALL_LINUX.md.

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

WHEELHOUSE=wheelhouse
REQ=requirements.txt
VENV=env

[[ -f "$REQ" ]] || { echo "[install_offline] ERROR: $REQ not found in $PWD." >&2; exit 1; }
if [[ ! -d "$WHEELHOUSE" ]]; then
    echo "[install_offline] ERROR: $WHEELHOUSE/ not found." >&2
    echo "[install_offline] Copy the wheelhouse from the dev bundle first (scripts/build_wheelhouse.sh)." >&2
    exit 1
fi

PY=""
for candidate in python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [[ -z "$PY" ]]; then
    echo "[install_offline] ERROR: no python3.12 / python3.11 found on PATH." >&2
    exit 1
fi
echo "[install_offline] Using Python: $PY ($("$PY" --version))"

if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "[install_offline] Creating virtual environment in $VENV/ ..."
    "$PY" -m venv "$VENV"
else
    echo "[install_offline] Reusing existing venv in $VENV/."
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/hf_home"
export TOKENIZERS_PARALLELISM=false
# Usage reports of onnxruntime, ultralytics and albumentations, off (KI-191).
export ORT_DISABLE_TELEMETRY=1
export YOLO_OFFLINE=true
export NO_ALBUMENTATIONS_UPDATE=1
export ALBUMENTATIONS_NO_TELEMETRY=1

echo
echo "[install_offline] Installing packages from $WHEELHOUSE/ (no index, offline) ..."
if ! python -m pip install --no-index --find-links="./$WHEELHOUSE" -r "$REQ"; then
    echo
    echo "[install_offline] ERROR: offline pip install failed." >&2
    echo "[install_offline]   - The wheelhouse must be complete AND built for THIS Python" >&2
    echo "[install_offline]     minor version + Linux x86_64 (rebuild: scripts/build_wheelhouse.sh)." >&2
    exit 1
fi

echo
echo "[install_offline] Verifying the offline install (imports + app boot) ..."
python scripts/verify_offline_install.py

echo
echo "[install_offline] SUCCESS. Start the app with:  ./start_offline_ai.sh"
echo "[install_offline] (Tip: verify model files too with"
echo "[install_offline]   python scripts/verify_offline_install.py --require-models --phase 1)"
