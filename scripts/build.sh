#!/usr/bin/env bash
# Configure, build and test on Linux. Usage: scripts/build.sh [--no-cuda] [--sanitize] [--install PREFIX]
set -euo pipefail
cd "$(dirname "$0")/.."
args=(-S . -B build)
inst=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-cuda)  args+=(-DAV1C_WITH_CUDA=OFF) ;;
    --sanitize) args+=(-DAV1C_SANITIZE=ON) ;;
    --install)  inst="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac; shift
done
cmake "${args[@]}"
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
[ -n "$inst" ] && cmake --install build --prefix "$inst"
echo "built: build/av1cuda --help"
