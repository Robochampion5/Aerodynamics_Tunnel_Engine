#!/bin/bash
# ===========================================================================
# run_tests.sh — native C++ engine tests + JS geometry tests
#   ./tests/run_tests.sh           full suite (includes ~20 s Strouhal run)
#   ./tests/run_tests.sh --quick   skip the long vortex-shedding validation
# ===========================================================================
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

echo "── C++ engine (native, -DLBM_THREADS) ──"
${CXX:-c++} -O3 -std=c++17 -DLBM_THREADS -pthread -Wall -Wextra \
    "$DIR/test_engine.cpp" -o "$OUT/test_engine"
"$OUT/test_engine" "$@"

echo ""
echo "── JS geometry (node) ──"
node "$DIR/test_geometry.js"
