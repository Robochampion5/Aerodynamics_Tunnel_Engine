#!/bin/bash
# ===========================================================================
# build.sh — Compile engine.cpp to WebAssembly via Emscripten
# ===========================================================================
# Prerequisites: Emscripten SDK (emcc/em++) must be on PATH.
#   source /path/to/emsdk/emsdk_env.sh
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="${SCRIPT_DIR}/phase2_cpp/engine.cpp"
OUT_DIR="${SCRIPT_DIR}/public"

echo "─────────────────────────────────────────────"
echo "  LBM Engine → WebAssembly Build"
echo "─────────────────────────────────────────────"
echo "  Source:  ${SRC}"
echo "  Output:  ${OUT_DIR}/engine.{js,wasm}"
echo ""

em++ "${SRC}" \
    -O3 \
    -s WASM=1 \
    -s ALLOW_MEMORY_GROWTH=1 \
    -s MODULARIZE=0 \
    -s ENVIRONMENT='web,worker' \
    -s EXPORTED_FUNCTIONS='[
        "_init_engine",
        "_step_engine",
        "_set_boundary",
        "_get_ux_ptr",
        "_get_uy_ptr",
        "_get_rho_ptr",
        "_get_force_x",
        "_get_force_y",
        "_get_width",
        "_get_height",
        "_get_num_cells",
        "_malloc",
        "_free"
    ]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap"]' \
    -s NO_EXIT_RUNTIME=1 \
    -s TOTAL_MEMORY=67108864 \
    -s ASSERTIONS=0 \
    --no-entry \
    -o "${OUT_DIR}/engine.js"

echo ""
echo "  ✓ Build complete."
echo "  engine.wasm: $(wc -c < "${OUT_DIR}/engine.wasm" | tr -d ' ') bytes"
echo "  engine.js:   $(wc -c < "${OUT_DIR}/engine.js" | tr -d ' ') bytes"
echo "─────────────────────────────────────────────"
