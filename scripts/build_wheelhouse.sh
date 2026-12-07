#!/usr/bin/env bash
# build_wheelhouse.sh -- download every package in requirements.txt (and all
# transitive dependencies) into wheelhouse/ on a NETWORKED Linux dev machine
# (the Linux counterpart of build_wheelhouse.bat).
#
# Run it with the SAME Python minor version (3.11 or 3.12) and architecture as
# the offline target, then copy wheelhouse/ over and run
# scripts/install_offline.sh there. See docs/INSTALL_LINUX.md.

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

REQ=requirements.txt
WHEELHOUSE=wheelhouse
PY="${PYTHON:-python3}"

[[ -f "$REQ" ]] || { echo "[build_wheelhouse] ERROR: $REQ not found in $PWD." >&2; exit 1; }
command -v "$PY" >/dev/null 2>&1 || { echo "[build_wheelhouse] ERROR: '$PY' not on PATH (set PYTHON=python3.12)." >&2; exit 1; }
echo "[build_wheelhouse] Using: $PY ($("$PY" --version))"

mkdir -p "$WHEELHOUSE"
"$PY" -m pip install --upgrade pip wheel
echo "[build_wheelhouse] Downloading packages from $REQ into $WHEELHOUSE/ (large) ..."
"$PY" -m pip download -r "$REQ" -d "$WHEELHOUSE"

COUNT=$(find "$WHEELHOUSE" -maxdepth 1 -type f | wc -l)
echo "[build_wheelhouse] Done: $COUNT file(s) in $WHEELHOUSE/"
echo "[build_wheelhouse] Next: python scripts/download_all.py --phase 1   (fetch models)"
