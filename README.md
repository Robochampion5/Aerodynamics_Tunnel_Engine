# D2Q9 MRT Lattice Boltzmann Wind Tunnel

A real-time computational fluid dynamics (CFD) simulation running entirely in the browser. Built on a D2Q9 Multiple-Relaxation-Time (MRT) Lattice Boltzmann engine compiled to WebAssembly, rendered via WebGL 2.0 fragment shaders.

![D2Q9 MRT](https://img.shields.io/badge/Method-D2Q9_MRT-blue)
![WebAssembly](https://img.shields.io/badge/Engine-WebAssembly-blueviolet)
![WebGL 2.0](https://img.shields.io/badge/Render-WebGL_2.0-green)

---

## Features

- **MRT Collision Operator** — Fully unrolled moment-space transformation for D2Q9 lattice; separate relaxation rates for stress, energy, and conserved moments
- **Bouzidi Interpolated Bounce-Back** — Sub-grid boundary resolution with two-case interpolation (`q ≤ 0.5` and `q > 0.5`), eliminating staircase artifacts on curved surfaces
- **Zou-He Boundary Conditions** — Velocity inlet and zero-gradient outlet for open wind-tunnel flow
- **Momentum Exchange** — Real-time drag (Fx) and lift (Fy) force computation on solid bodies
- **WebGL 2.0 GPU Rendering** — Full-screen triangle trick with `RG32F` data textures; GLSL color ramp from navy → cyan → green → yellow → orange
- **Web Worker Isolation** — Physics runs off the main thread via transferable `ArrayBuffer` messaging (zero-copy transfer)
- **CFL Safety Governor** — Mach number clamped below 0.3 to prevent numerical instability
- **4 Built-In Profiles** — NACA 0012 airfoil, cylinder (Von Kármán), sports car, semi-truck

## Project Structure

```
Aerodynamics/
├── Project_Brief.md              # Architectural master brief
├── phased_execution_plan.md      # Phase descriptions & objectives
├── lbm-engine/
│   ├── build.sh                  # Emscripten build script (em++) → engine.* and engine-mt.*
│   ├── serve.py                  # Dev server with COOP/COEP headers
│   ├── phase1_python/            # Python/NumPy reference implementation
│   │   ├── constants.py          #   D2Q9 lattice constants, M/M_inv
│   │   ├── engine.py             #   Vectorized MRT collision + streaming
│   │   └── main.py               #   Cylinder flow validation driver
│   ├── phase2_cpp/
│   │   └── engine.cpp            # C++ SoA engine with Bouzidi BCs
│   ├── tests/
│   │   ├── run_tests.sh          # Test runner (C++ then JS)
│   │   ├── test_engine.cpp       # Native C++ engine tests
│   │   └── test_geometry.js      # JS geometry tests (node)
│   └── public/
│       ├── index.html            # UI: floating panels, sliders, telemetry
│       ├── main.js               # WebGL 2.0 renderer + app state machine
│       └── worker.js             # Web Worker: Wasm instantiation & physics loop
```

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| **Emscripten SDK** | 3.x+ | Compiles `engine.cpp` → WebAssembly |
| **Python 3** | 3.8+ | Dev server (`serve.py`) |
| **C++17 compiler** | — | Native engine tests (`$CXX`, default `c++`) |
| **Node.js** | — | JS geometry tests (`tests/test_geometry.js`) |
| **Modern Browser** | Chrome 91+ / Firefox 89+ / Safari 15.2+ | WebGL 2.0 + Web Workers |

### Installing Emscripten

```bash
git clone https://github.com/emscripten-core/emsdk.git
cd emsdk
./emsdk install latest
./emsdk activate latest
source ./emsdk_env.sh
```

## Build & Run

### 1. Compile the Wasm engine

```bash
cd lbm-engine
chmod +x build.sh
./build.sh
```

`build.sh` compiles `phase2_cpp/engine.cpp` into two variants in `public/`:

- `engine.js` / `engine.wasm`: single-threaded; works without cross-origin isolation.
- `engine-mt.js` / `engine-mt.wasm`: pthreads build (`-DLBM_THREADS -pthread`) over a SharedArrayBuffer heap. Requires cross-origin isolation (see step 2). The thread pool defaults to 4 workers and can be set via `Module.lbmThreads`.

`build.sh` uses `em++` from `PATH`; if it is missing, it sources `$HOME/emsdk/emsdk_env.sh` or `$EMSDK/emsdk_env.sh`, and exits with an error if neither works.

### 2. Start the dev server

```bash
python3 serve.py [port]   # default port 8080
```

The server adds the required cross-origin isolation headers (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) and serves `public/` on `http://localhost:8080`. SharedArrayBuffer, which the `engine-mt` build needs, is only available in a cross-origin isolated page, so load the app through this server rather than opening the files directly.

### 3. Open in browser

Navigate to [http://localhost:8080](http://localhost:8080). Select a vehicle profile, adjust inlet velocity, and press **▶ Play**.

> **Note:** The Wasm build artifacts (`engine.js` and `engine.wasm`) are excluded from version control via `.gitignore`. You must run `./build.sh` after cloning before the app will work.

## Run Tests

```bash
cd lbm-engine
./tests/run_tests.sh           # full suite (includes ~20 s vortex-shedding run)
./tests/run_tests.sh --quick   # skip the long vortex-shedding validation
```

The script compiles `tests/test_engine.cpp` natively (`${CXX:-c++} -O3 -std=c++17 -DLBM_THREADS -pthread`) and runs it with any arguments passed through, then runs `node tests/test_geometry.js`. It does not need Emscripten.

## Controls

| Control | Range | Effect |
|---------|-------|--------|
| **Profile** | NACA 0012 / Cylinder / Sports Car / Semi-Truck | Switches solid body geometry |
| **Inlet Velocity** | 0.001 – 0.170 | Free-stream speed (lattice units) |
| **Kinematic Viscosity (ν)** | 0.001 – 0.100 | Fluid viscosity; lower = higher Reynolds |
| **Steps / Frame** | 1 – 50 | Physics substeps per render frame |

## Telemetry

- **Render FPS** — Browser animation frame rate
- **Grid Steps/s** — LBM iterations per second across 1024×512 = 524,288 cells
- **Mach Number** — `u_inlet / c_s` where `c_s = 1/√3 ≈ 0.5774` (⚠ warns if > 0.25)
- **Reynolds Number** — `u_inlet × N_x / ν`
- **Drag / Lift** — Raw momentum-exchange forces on the solid body

## Technical Details

### Memory Layout

The engine uses a Structure-of-Arrays (SoA) layout with 1D flattened indexing (`idx = y * width + x`). Distribution functions are stored as `f[i * num_cells + idx]` for cache-friendly sequential access on silicon without L3 cache.

### MRT Relaxation

The 9 relaxation rates are:

| Index | Moment | Rate | Role |
|-------|--------|------|------|
| s₀ | ρ (density) | 0 | Conserved |
| s₁ | e (energy) | 1.4 | Bulk viscosity |
| s₂ | ε (energy²) | 1.4 | — |
| s₃ | jₓ (x-momentum) | 0 | Conserved |
| s₄ | qₓ (energy flux x) | 1.2 | — |
| s₅ | jᵧ (y-momentum) | 0 | Conserved |
| s₆ | qᵧ (energy flux y) | 1.2 | — |
| s₇ | pₓₓ (stress) | `1/(3ν+0.5)` | Kinematic viscosity |
| s₈ | pₓᵧ (stress) | `1/(3ν+0.5)` | Kinematic viscosity |

### Bouzidi Interpolation

For a fluid node at distance `q ∈ (0,1]` from the boundary wall along lattice direction `i`:

- **q ≤ 0.5:** `f̄ᵢ = 2q·f*ᵢ + (1−2q)·fᵢ` (interpolate with pre-collision value)
- **q > 0.5:** `f̄ᵢ = (1/2q)·f*ᵢ + (1−1/2q)·f*ᵢ̄` (interpolate with opposite-direction post-collision)

## Architecture Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Python/NumPy algorithmic verification | ✅ Complete |
| 2 | Cache-optimized C++ engine (SoA, unrolled MRT) | ✅ Complete |
| 3 | WebAssembly compilation (`extern "C"` API) | ✅ Complete |
| 4 | Web Worker concurrency layer | ✅ Complete |
| 5 | WebGL 2.0 GPU rendering pipeline | ✅ Complete |
| 6 | Bouzidi interpolation & vehicle profiles | ✅ Complete |
| 7 | UI/UX guardrails & telemetry | ✅ Complete |

## License

MIT
