# ARCHITECTURAL MASTER BRIEF & EXECUTION PLAN
**Web-Native D2Q9 MRT Lattice Boltzmann Wind Tunnel**

## 1. Executive Summary & Core Objective
This project defines the architecture for a real-time, high-Reynolds-number computational fluid dynamics (CFD) engine executed entirely within a standard web browser. The primary objective is to simulate and visualize turbulent aerodynamic flow—specifically Von Karman vortex shedding and boundary layer separation—over complex 2D vehicle silhouettes (sports cars, trucks, airfoils) at a minimum grid resolution of 1024x512, sustaining a strict 60 Frames Per Second (FPS).

To achieve native-level performance in a web client, this architecture strictly prohibits standard JavaScript physics loops, Canvas 2D rendering, and object-oriented memory models. The system relies on a highly optimized C++ backend compiled to WebAssembly (Wasm), memory-mapped to a JavaScript Web Worker via a Zero-Copy `SharedArrayBuffer`, and rendered parallelly using a WebGL fragment shader. 

## 2. Mathematical Foundation: D2Q9 MRT LBM
The engine abandons solving the macroscopic Navier-Stokes equations in favor of the mesoscopic Lattice Boltzmann Method (LBM). The fluid is modeled as a density distribution function $f_i(\mathbf{x}, t)$ moving across a discrete lattice.

*   **Lattice Model (D2Q9):** The grid is 2-Dimensional with 9 discrete velocity vectors ($\mathbf{c}_0$ to $\mathbf{c}_8$).
*   **The MRT Solution:** This engine implements a Multiple-Relaxation-Time (MRT) collision operator. The distribution functions are transformed into moment space using a $9 \times 9$ orthogonal transformation matrix $\mathbf{M}$:
    $$ \mathbf{m} = \mathbf{M} \mathbf{f} $$
    Collisions are calculated in moment space, allowing different physical properties to relax at different rates defined by a diagonal relaxation matrix $\mathbf{S}$:
    $$ \mathbf{m}^{*} = \mathbf{m} - \mathbf{S}(\mathbf{m} - \mathbf{m}^{eq}) $$
    The relaxed moments are transformed back to the velocity space for the streaming step:
    $$ \mathbf{f}^{*} = \mathbf{M}^{-1} \mathbf{m}^{*} $$

## 3. Systems Engineering & Memory Architecture
*   **Strict Structure of Arrays (SoA):** Object-oriented cell nodes are banned. The lattice is represented by flat, contiguous 1D vectors (`std::vector<float>`). Because your specific silicon lacks an L3 cache buffer, mapping 2D coordinates to a 1D contiguous block (`index = y * width + x`) is mandatory to prevent catastrophic cache misses during grid traversal.
*   **Data Type Downgrade (FP32):** All macroscopic and distribution arrays are strictly typed as 32-bit `float` to halve RAM bandwidth.
*   **Loop Fusing & Algebraic Unrolling:** The streaming and collision steps are fused. Nested loops for the $\mathbf{M}$ matrix multiplication are completely eliminated; the engine hardcodes the exact algebraic summations.

## 4. Concurrency & WebAssembly API
*   **Zero-Copy Memory Mapping:** Standard structured cloning causes severe garbage collection stuttering. The C++ engine exports raw memory pointers (`uintptr_t`) for density and velocity arrays. The JavaScript Web Worker casts a `Float32Array` directly over Wasm linear memory.

## 5. Sub-Grid Geometry & Boundary Resolution
*   **Bouzidi Interpolation:** For boundary nodes, the engine calculates the exact fractional sub-grid distance $q$ between the fluid node and the true curved boundary of the vehicle, allowing smooth aerodynamic flow over curved windshields and rear spoilers.

## 6. GPU Rendering Pipeline
*   **Data Textures:** The Web Worker passes the `SharedArrayBuffer` containing the macroscopic velocity array $(u_x, u_y)$ to the main thread's WebGL 2.0 context as a 2D floating-point data texture.

## 7. UI/UX Guardrails & State Machine
*   **CFL Condition Clamping:** If a user increases the "Inlet Velocity" slider, the state machine mathematically calculates the Mach number and throttles input if it approaches $0.3$ to prevent engine collapse.

---

# EXECUTION PHASES

## Phase 1: Algorithmic Verification (Python/NumPy) - [COMPLETED]
*   Hardcode D2Q9 lattice weights, directional vectors, and the MRT transformation matrix $\mathbf{M}$.
*   Vectorize the streaming and collision steps using NumPy.

## Phase 2: Cache-Optimized C++ Engine - [COMPLETED]
*   **Structure of Arrays (SoA):** Allocate flat, continuous 1D arrays for `f_in` and `f_out`.
*   **Loop Fusing & Math Unrolling:** Combine streaming and collision into a single pass. Hardcode the exact algebraic sums for the MRT moment transformations. Replace modulo integer division with branch-predicted bounds checking.

## Phase 3: WebAssembly & Zero-Copy Architecture - [COMPLETED]
*   Establish an `extern "C"` API to expose the C++ functions to Wasm.
*   Export raw memory addresses (`uintptr_t`) for macroscopic arrays.
*   Compile with `em++` using `-O3` and `-s ALLOW_MEMORY_GROWTH=1`.

## Phase 4: Web Worker Concurrency & State Management - [COMPLETED]
*   Instantiate the Wasm module inside a dedicated Web Worker.
*   Cast JavaScript `Float32Array` views directly over the exported Wasm memory pointers. 

## Phase 5: WebGL GPU Rendering Pipeline - [COMPLETED]
*   Pass the velocity data to the main thread's WebGL context as a dynamic RG32F data texture.
*   Write a GLSL fragment shader to read velocities and map to a high-contrast color ramp.

## Phase 6: Sub-Grid Geometry & Vehicle Wind Tunnel - [COMPLETED]
*   Implement vector parsing for imported vehicle silhouettes.
*   Implement Bouzidi interpolation for fractional boundary conditions.

## Phase 7: UI/UX Guardrails & Telemetry - [COMPLETED]
*   Implement a state machine to dynamically link Inlet Velocity and Fluid Viscosity sliders.
*   Batch DOM telemetry updates via `requestAnimationFrame`.