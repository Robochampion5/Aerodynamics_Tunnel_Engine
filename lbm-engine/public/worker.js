// ===========================================================================
// worker.js — Web Worker: Wasm LBM Engine Concurrency Layer
// ===========================================================================
// Instantiates the Emscripten-compiled Wasm module, casts Float32Array views
// directly over the Wasm linear memory heap, and exposes the underlying
// ArrayBuffer to the main thread via postMessage transfer.
//
// MEMORY CONTRACT:
//   The Wasm module's linear memory (wasmMemory.buffer) is an ArrayBuffer.
//   We do NOT use SharedArrayBuffer here because Emscripten's memory growth
//   invalidates all views over a SharedArrayBuffer (the spec forbids growing
//   a shared WebAssembly.Memory). Instead, after each physics batch, we
//   send a snapshot of the macroscopic arrays to the main thread via
//   Transferable postMessage (zero-copy for the transfer itself).
//
//   If cross-origin isolation headers are configured and the grid is fixed,
//   the main thread can directly reference the same backing buffer via
//   the memory export. We handle both paths.
// ===========================================================================

'use strict';

let Module = null;
let wasmMemory = null;
let wasmExports = null;

// Cached views — re-created if memory grows
let uxView = null;
let uyView = null;
let rhoView = null;

// Grid dimensions
let NX = 0;
let NY = 0;
let numCells = 0;

// Simulation parameters (mutable from main thread)
let inletVelocity = 0.04;
let viscosity = 0.02;

// Physics step batching: how many LBM steps per message back to renderer
let stepsPerFrame = 10;

// Telemetry
let stepCount = 0;
let lastTelemetryTime = performance.now();
let stepsPerSecond = 0;

// Run state
let running = false;
let animFrameId = null;

// ===========================================================================
// Relaxation rates from viscosity
// ===========================================================================
// For D2Q9 MRT, the kinematic viscosity ν relates to the stress relaxation
// rate s_ν via:  ν = (1/s_ν - 0.5) / 3
//           =>  s_ν = 1 / (3ν + 0.5)
//
// The other relaxation rates (bulk viscosity, energy, energy-squared, etc.)
// are set to standard stable values. s0 (density) = 0 always (conserved).
// ===========================================================================
function computeRelaxationRates(nu) {
    const s_nu = 1.0 / (3.0 * nu + 0.5);

    // Standard MRT relaxation vector for D2Q9:
    // s0 = 0 (density, conserved)
    // s1 = 1.4 (energy)
    // s2 = 1.4 (energy squared)
    // s3 = 0 (x-momentum, conserved)
    // s4 = 1.2 (energy flux x)
    // s5 = 0 (y-momentum, conserved)
    // s6 = 1.2 (energy flux y)
    // s7 = s_nu (stress tensor, pxx - pyy)
    // s8 = s_nu (stress tensor, pxy)
    return [0.0, 1.4, 1.4, 0.0, 1.2, 0.0, 1.2, s_nu, s_nu];
}

// ===========================================================================
// Rebuild Float32Array views over Wasm memory at current pointer positions
// ===========================================================================
function rebuildViews() {
    if (!wasmExports) return;

    const uxPtr  = wasmExports._get_ux_ptr();
    const uyPtr  = wasmExports._get_uy_ptr();
    const rhoPtr = wasmExports._get_rho_ptr();

    const heap = wasmMemory.buffer;

    // Cast Float32Array directly onto the Wasm heap — zero copy
    uxView  = new Float32Array(heap, uxPtr,  numCells);
    uyView  = new Float32Array(heap, uyPtr,  numCells);
    rhoView = new Float32Array(heap, rhoPtr, numCells);
}

// ===========================================================================
// Physics loop — called via setTimeout to yield control back to message queue
// ===========================================================================
function physicsLoop() {
    if (!running) return;

    const S = computeRelaxationRates(viscosity);

    for (let batch = 0; batch < stepsPerFrame; batch++) {
        wasmExports._step_engine(
            S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8],
            inletVelocity
        );
        stepCount++;
    }

    // Views may have been invalidated by memory growth inside step_engine
    // (Emscripten's ALLOW_MEMORY_GROWTH). Rebuild unconditionally — the
    // Float32Array constructor is cheap when buffer hasn't changed.
    if (wasmMemory.buffer !== uxView.buffer) {
        rebuildViews();
    }

    // Snapshot the macroscopic arrays for the renderer.
    // We copy into fresh buffers and transfer them (zero-copy postMessage).
    const uxSnap  = new Float32Array(numCells);
    const uySnap  = new Float32Array(numCells);
    const rhoSnap = new Float32Array(numCells);

    uxSnap.set(uxView);
    uySnap.set(uyView);
    rhoSnap.set(rhoView);

    // Telemetry: compute steps/second
    const now = performance.now();
    const dt = now - lastTelemetryTime;
    if (dt >= 500) {
        stepsPerSecond = (stepCount / dt) * 1000;
        stepCount = 0;
        lastTelemetryTime = now;
    }

    // Transfer ownership of the typed array buffers to main thread
    self.postMessage({
        type: 'frame',
        ux:  uxSnap.buffer,
        uy:  uySnap.buffer,
        rho: rhoSnap.buffer,
        nx:  NX,
        ny:  NY,
        forceX: wasmExports._get_force_x(),
        forceY: wasmExports._get_force_y(),
        stepsPerSecond: stepsPerSecond
    }, [uxSnap.buffer, uySnap.buffer, rhoSnap.buffer]);

    // Yield then schedule next iteration
    setTimeout(physicsLoop, 0);
}

// ===========================================================================
// Set boundary geometry from main thread
// ===========================================================================
function setBoundary(solidMask, qArray) {
    if (!wasmExports) return;

    // Allocate in Wasm linear memory
    const solidBytes = numCells;
    const solidPtr = wasmExports._malloc(solidBytes);
    const solidHeap = new Uint8Array(wasmMemory.buffer, solidPtr, solidBytes);
    solidHeap.set(new Uint8Array(solidMask));

    let qPtr = 0;
    if (qArray && qArray.byteLength > 0) {
        const qFloats = 9 * numCells;
        qPtr = wasmExports._malloc(qFloats * 4);
        const qHeap = new Float32Array(wasmMemory.buffer, qPtr, qFloats);
        qHeap.set(new Float32Array(qArray));
    }

    wasmExports._set_boundary(solidPtr, qPtr);

    wasmExports._free(solidPtr);
    if (qPtr !== 0) wasmExports._free(qPtr);

    rebuildViews();
}

// ===========================================================================
// Message handler
// ===========================================================================
self.onmessage = async function(e) {
    const msg = e.data;

    switch (msg.type) {
        case 'init': {
            NX = msg.nx || 1024;
            NY = msg.ny || 512;
            numCells = NX * NY;
            inletVelocity = msg.inletVelocity || 0.04;
            viscosity = msg.viscosity || 0.02;
            stepsPerFrame = msg.stepsPerFrame || 10;

            // Load the Emscripten glue + Wasm
            // The Emscripten glue (engine.js) expects to be loaded
            // in a context where `Module` is configurable.
            Module = {
                locateFile: function(path) {
                    // Resolve Wasm binary relative to worker location
                    return (msg.wasmDir || '') + path;
                },
                onRuntimeInitialized: function() {
                    wasmExports = Module;
                    wasmMemory = Module.asm ? Module.asm.d : Module.wasmMemory;

                    // If wasmMemory is not directly exposed, dig into exports
                    if (!wasmMemory && Module.HEAPU8) {
                        wasmMemory = { buffer: Module.HEAPU8.buffer };
                    }

                    // Initialize the engine
                    wasmExports._init_engine(NX, NY, inletVelocity);
                    rebuildViews();

                    self.postMessage({ type: 'ready', nx: NX, ny: NY });
                }
            };

            // Import the Emscripten glue script
            importScripts((msg.wasmDir || '') + 'engine.js');
            break;
        }

        case 'start': {
            if (!running) {
                running = true;
                stepCount = 0;
                lastTelemetryTime = performance.now();
                physicsLoop();
            }
            break;
        }

        case 'stop': {
            running = false;
            break;
        }

        case 'set_params': {
            if (msg.inletVelocity !== undefined) inletVelocity = msg.inletVelocity;
            if (msg.viscosity !== undefined) viscosity = msg.viscosity;
            if (msg.stepsPerFrame !== undefined) stepsPerFrame = msg.stepsPerFrame;
            break;
        }

        case 'set_boundary': {
            setBoundary(msg.solidMask, msg.qArray || null);
            break;
        }

        case 'reset': {
            running = false;
            inletVelocity = msg.inletVelocity || inletVelocity;
            if (wasmExports) {
                wasmExports._init_engine(NX, NY, inletVelocity);
                rebuildViews();
                if (msg.solidMask) {
                    setBoundary(msg.solidMask, msg.qArray || null);
                }
            }
            self.postMessage({ type: 'reset_done' });
            break;
        }
    }
};
