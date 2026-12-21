#!/bin/bash
# ===========================================================================
# build.sh — Compile engine.cpp to WebAssembly via Emscripten
# ===========================================================================
# Produces two variants in public/:
#   engine.js/.wasm     single-threaded fallback (works without COOP/COEP)
#   engine-mt.js/.wasm  pthreads build over a SharedArrayBuffer heap
#                       (needs cross-origin isolation; see serve.py)
# Prerequisites: Emscripten SDK on PATH (source /path/to/emsdk/emsdk_env.sh)
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="${SCRIPT_DIR}/phase2_cpp/engine.cpp"
OUT_DIR="${SCRIPT_DIR}/public"

if ! command -v em++ >/dev/null 2>&1; then
    for env in "$HOME/emsdk/emsdk_env.sh" "${EMSDK:-/nonexistent}/emsdk_env.sh"; do
        if [ -f "$env" ]; then source "$env" >/dev/null 2>&1; break; fi
    done
fi
command -v em++ >/dev/null 2>&1 || { echo "em++ not found: install/activate the Emscripten SDK"; exit 1; }

EXPORTS='["_init_engine","_step_engine","_step_batch","_set_relaxation","_set_smagorinsky",
"_set_boundary","_get_ux_ptr","_get_uy_ptr","_get_rho_ptr","_get_display_ptr","_get_solid_ptr",
"_get_force_x","_get_force_y","_get_mass","_get_max_speed","_get_width","_get_height",
"_get_num_cells","_get_threads","_get_link_count","_get_steps","_malloc","_free"]'
EXPORTS="$(echo "$EXPORTS" | tr -d '\n')"

COMMON=(
    -std=c++17 -O3 -msimd128 -fno-exceptions
    -s WASM=1
    -s ALLOW_MEMORY_GROWTH=1
    -s INITIAL_MEMORY=134217728
    -s MAXIMUM_MEMORY=1073741824
    -s ENVIRONMENT='web,worker'
    -s EXPORTED_FUNCTIONS="${EXPORTS}"
    -s EXPORTED_RUNTIME_METHODS='["HEAPU8"]'
    -s ASSERTIONS=0
    --no-entry
)

echo "─────────────────────────────────────────────"
echo "  LBM Engine → WebAssembly Build"
echo "─────────────────────────────────────────────"

echo "  [1/2] single-threaded  → engine.{js,wasm}"
em++ "${SRC}" "${COMMON[@]}" -o "${OUT_DIR}/engine.js"

echo "  [2/2] pthreads (SAB)   → engine-mt.{js,wasm}"
em++ "${SRC}" "${COMMON[@]}" -DLBM_THREADS -pthread \
    -s PTHREAD_POOL_SIZE='Module.lbmThreads||4' \
    -s PTHREAD_POOL_SIZE_STRICT=0 \
    -Wno-pthreads-mem-growth \
    -o "${OUT_DIR}/engine-mt.js"

echo ""
for f in engine.wasm engine.js engine-mt.wasm engine-mt.js; do
    printf "  %-16s %8s bytes\n" "$f" "$(wc -c < "${OUT_DIR}/$f" | tr -d ' ')"
done
echo "  ✓ Build complete."
echo "─────────────────────────────────────────────"
