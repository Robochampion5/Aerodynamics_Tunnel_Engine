# EXECUTION PHASES: LBM Engine to WebGL Wind Tunnel

## Phase 1: Algorithmic Verification (Python/NumPy) - [COMPLETED]
**Objective:** Prove the MRT collision mathematics before touching compiled memory.
*   Hardcode D2Q9 lattice weights, directional vectors, and the MRT transformation matrix $M$.
*   Vectorize the streaming and collision steps using NumPy to prevent dynamic array allocation inside the hot loop.
*   **Verification:** Generate a stable Von Karman vortex street behind a simple cylinder at high velocity without triggering numerical diffusion or a NaN explosion.

## Phase 2: Cache-Optimized C++ Engine (The Memory Bottleneck) - [COMPLETED]
**Objective:** Port the engine to C++ to bypass Python's memory overhead, explicitly designing for silicon without an L3 cache.
*   **Structure of Arrays (SoA):** Allocate 9 flat, continuous 1D arrays for `f_in` and `f_out` to protect the L1/L2 cache. 
*   **Loop Fusing:** Combine streaming and collision into a single "Push" pass over the arrays to minimize RAM fetching.
*   **Math Unrolling:** Eliminate nested loops for sparse matrix multiplication. Hardcode the exact algebraic sums for the MRT moment transformations. Replace expensive modulo integer division with branch-predicted bounds checking.

## Phase 3: WebAssembly & Zero-Copy Architecture - [COMPLETED]
**Objective:** Compile the C++ engine to bytecode and expose memory to JavaScript.
*   Establish an `extern "C"` API to expose the C++ functions to the Wasm environment.
*   Make macroscopic arrays (`u_x`, `u_y`, `rho`) public and export their raw memory addresses (`uintptr_t`).
*   Compile strictly with `em++` (the C++ linker) using `-O3` optimization and `-s ALLOW_MEMORY_GROWTH=1`.

## Phase 4: Web Worker Concurrency & State Management - [COMPLETED]
**Objective:** Isolate the physics engine to maintain 60 FPS on the DOM.
*   Instantiate the Wasm module inside a dedicated Web Worker.
*   Configure the local dev server with strict cross-origin isolation headers (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) to unlock the `SharedArrayBuffer` API.
*   Cast JavaScript `Float32Array` views directly over the exported Wasm memory pointers. 

## Phase 5: WebGL GPU Rendering Pipeline - [COMPLETED]
**Objective:** Offload pixel painting to the GPU; Canvas 2D API will throttle the application.
*   Pass the velocity data from the Web Worker to the main thread's WebGL context as a dynamic RG32F data texture via transferable ArrayBuffer (zero-copy postMessage).
*   Write a GLSL fragment shader to read the macroscopic velocity $(u_x, u_y)$ from the texture.
*   Implement a high-contrast color ramp within the shader (e.g., dark background, vibrant cyan for low velocity, intense orange/white for high-velocity slipstreams).

## Phase 6: Sub-Grid Geometry & Vehicle Wind Tunnel - [COMPLETED]
**Objective:** Transform the fluid box into an aerodynamic testing facility.
*   Implement vector parsing for imported vehicle silhouettes.
*   Map vector paths to the 2D discrete grid using a boolean mask.
*   **The Bouzidi Interpolation:** Implement fractional boundary conditions. Calculate the exact sub-grid distance between the fluid node and the vehicle's curved surface to eliminate artificial staircase friction on sports car profiles. Compute lift and drag coefficients by integrating momentum exchange along this boundary.

## Phase 7: UI/UX Guardrails & Telemetry - [COMPLETED]
**Objective:** Build the interactive control surface prototyped in Figma while protecting the physics engine from invalid states.
*   Implement a state machine to dynamically link Inlet Velocity and Fluid Viscosity sliders.
*   Mathematically throttle user inputs to prevent the Mach number from exceeding the CFL condition limit (which would instantly crash the Wasm module).
*   Batch DOM telemetry updates (FPS, Grid Updates/Sec, Drag Coefficient) via `requestAnimationFrame` to prevent UI thrashing.