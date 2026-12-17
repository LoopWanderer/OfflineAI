#!/usr/bin/env bash
# build_llama_cpp_linux.sh -- build llama.cpp's `llama-server` with CUDA on
# Linux and install it at engines/llama_cpp/llama-server, where
# backend/config.py (LLAMA_SERVER_EXE) looks for it.
#
# The Windows bundle uses the prebuilt llama.cpp release (llama-server.exe);
# upstream does not publish a Linux CUDA binary, so Linux builds from source.
#
# Prerequisites (Ubuntu/Debian):
#   sudo apt-get install build-essential git
#   CUDA toolkit with nvcc + cuBLAS headers, e.g. from NVIDIA's apt repo:
#     sudo apt-get install cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-nvml-dev-12-8
#   CMake >= 3.18 (Ubuntu 20.04's 3.16 is too old: `pip install cmake`)
#
# Usage:
#   scripts/build_llama_cpp_linux.sh [git-ref]
# Env:
#   CUDA_HOME           default /usr/local/cuda (falls back to the newest /usr/local/cuda-*)
#   CUDA_ARCHITECTURES  default "native" (the GPU in this machine); e.g. "89" for Ada
#   LLAMA_CPP_REF       git tag/commit to build (or pass as $1); default: latest master
#   JOBS                parallel build jobs (default: nproc)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
REF="${1:-${LLAMA_CPP_REF:-}}"
SRC="$REPO_ROOT/engines/llama_cpp/src"
DEST="$REPO_ROOT/engines/llama_cpp"
JOBS="${JOBS:-$(nproc)}"

if [[ -z "${CUDA_HOME:-}" ]]; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        CUDA_HOME=/usr/local/cuda
    else
        CUDA_HOME="$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -1 || true)"
    fi
fi
NVCC="$CUDA_HOME/bin/nvcc"
[[ -x "$NVCC" ]] || { echo "[build_llama_cpp] ERROR: nvcc not found (CUDA_HOME=$CUDA_HOME)." >&2; exit 1; }
command -v cmake >/dev/null || { echo "[build_llama_cpp] ERROR: cmake not on PATH." >&2; exit 1; }
echo "[build_llama_cpp] nvcc: $("$NVCC" --version | tail -1)"
echo "[build_llama_cpp] cmake: $(cmake --version | head -1)"

mkdir -p "$DEST"
if [[ ! -d "$SRC/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch --tags origin
if [[ -n "$REF" ]]; then
    git -C "$SRC" checkout --detach "$REF"
else
    git -C "$SRC" checkout --detach origin/HEAD
fi
echo "[build_llama_cpp] building llama.cpp at $(git -C "$SRC" describe --tags --always)"

cmake -S "$SRC" -B "$SRC/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF
cmake --build "$SRC/build" --config Release -j "$JOBS" --target llama-server

install -m 0755 "$SRC/build/bin/llama-server" "$DEST/llama-server"
echo "[build_llama_cpp] installed: $DEST/llama-server"

# Bundle the CUDA runtime libraries the binary links against into
# engines/llama_cpp/lib/, so it keeps working without the CUDA toolkit
# (e.g. after a container reset, or when copying engines/ to an offline
# machine). start_offline_ai.sh puts this folder on LD_LIBRARY_PATH.
mkdir -p "$DEST/lib"
ldd "$DEST/llama-server" \
    | awk '/libcudart|libcublas/ {print $3}' \
    | while read -r lib; do
        [[ -f "$lib" ]] || continue
        cp -L "$lib" "$DEST/lib/$(basename "$lib")"
        echo "[build_llama_cpp] bundled $(basename "$lib")"
    done
"$DEST/llama-server" --version 2>&1 | tail -2 || true
