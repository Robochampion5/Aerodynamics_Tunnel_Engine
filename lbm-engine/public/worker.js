// ===========================================================================
// worker.js — Web Worker: Wasm LBM engine host
// ===========================================================================
// * Loads engine-mt.js (pthreads, SharedArrayBuffer heap) when the page is
//   cross-origin isolated, otherwise the single-threaded engine.js.
// * Shared mode: the Wasm heap IS a SharedArrayBuffer. It is handed to the
//   main thread once; each frame only a pointer to the freshly written
//   (double-buffered) display field is posted — zero copies, zero GC.
// * Fallback mode: the display field is copied into a small pool of
//   ArrayBuffers that ping-pong between threads as Transferables.
// * Physics state machine: soft-start ramp, peak-local-Mach governor,
//   divergence detection + automatic recovery, adaptive step batching.
//
// Emscripten's pthread pool spawns its workers from this same script URL,
// so a pthread worker (named "em-pthread") just loads the runtime.
// ===========================================================================
'use strict';

if (self.name === 'em-pthread') {
    importScripts('engine-mt.js');
} else {
(function () {

importScripts('geometry.js');

const CS = 1 / Math.sqrt(3);          // lattice speed of sound
const LOCAL_MACH_THROTTLE = 0.42;     // governor engages above this peak local Mach
const LOCAL_MACH_RELEASE = 0.33;      // and relaxes below this
const RAMP_STEPS = 1500;              // soft-start length (steps)
const TARGET_BATCH_MS = 14;           // physics batch budget per published frame

let M = null;                          // Emscripten Module
let NX = 0, NY = 0, N = 0;
let threads = 1;
let shared = false;

const params = {
    inletVelocity: 0.06,
    viscosity: 0.002,
    smagorinsky: 0.12,
    autoSteps: true,
    stepsPerFrame: 10
};

let running = false;
let uEff = 0;              // inlet velocity actually applied (ramp × governor)
let govScale = 1;          // governor multiplier on the requested velocity
let batch = 4;
let stepMs = 5;
let totalSteps = 0;
let lastPostedBuffer = null;
let rateSteps = 0, rateT0 = performance.now(), stepsPerSecond = 0;
let loopScheduled = false;
const bufferPool = [];     // fallback mode: recycled frame buffers
const MAX_POOL = 3;
let poolOutstanding = 0;

function heap() {
    if (self.wasmMemory) return self.wasmMemory.buffer;
    return M.HEAPU8.buffer;
}

function applyRelaxation() {
    const sNu = 1 / (3 * params.viscosity + 0.5);
    // s_e, s_eps = 1.4 (bulk/energy), s_q = 1.2 (energy flux), s_nu from viscosity
    M._set_relaxation(1.4, 1.4, 1.2, 1.2, sNu, sNu);
    M._set_smagorinsky(params.smagorinsky);
}

function loadEngine(msg) {
    const wantThreads = Math.max(1, Math.min(msg.threads || 4, 16));
    const canShare = self.crossOriginIsolated === true && typeof SharedArrayBuffer !== 'undefined' && wantThreads > 1;

    const configure = (mt) => {
        self.Module = {
            lbmThreads: mt ? wantThreads - 1 : 0,
            locateFile: (p) => p,
            onRuntimeInitialized: () => onEngineReady(mt ? wantThreads : 1, mt),
            printErr: (t) => console.warn('[engine]', t)
        };
    };

    if (canShare) {
        try {
            configure(true);
            importScripts('engine-mt.js');
            return;
        } catch (err) {
            console.warn('[Worker] engine-mt.js unavailable, falling back to single thread:', err.message);
        }
    }
    configure(false);
    importScripts('engine.js');
}

function onEngineReady(nThreads, mt) {
    M = self.Module;
    threads = nThreads;
    M._init_engine(NX, NY, 0, threads);
    applyRelaxation();
    shared = mt && heap() instanceof SharedArrayBuffer;
    uEff = 0;
    post({
        type: 'ready', nx: NX, ny: NY, threads: M._get_threads(), shared,
        isolated: self.crossOriginIsolated === true
    });
}

function post(msg, transfer) {
    self.postMessage(msg, transfer || []);
}

// ---------------------------------------------------------------------------
// Geometry: rasterize in this worker, copy into Wasm memory, hand to engine
// ---------------------------------------------------------------------------
function setGeometry(spec) {
    const t0 = performance.now();
    let body;
    try {
        body = LBMGeometry.buildBody(spec, NX, NY);
    } catch (err) {
        post({ type: 'error', message: 'Geometry: ' + err.message });
        return;
    }
    const sPtr = M._malloc(N);
    const qPtr = M._malloc(9 * N * 4);
    new Uint8Array(heap(), sPtr, N).set(body.solidMask);
    new Float32Array(heap(), qPtr, 9 * N).set(body.qArray);
    M._set_boundary(sPtr, qPtr);
    M._free(sPtr);
    M._free(qPtr);

    const mask = body.solidMask;   // private copy: safe to transfer
    post({
        type: 'geometry',
        solidMask: mask.buffer,
        refLength: body.refLength,
        kind: body.kind,
        links: M._get_link_count(),
        solidCount: body.solidCount,
        ms: performance.now() - t0
    }, [mask.buffer]);
    publishFrame(0);
}

// ---------------------------------------------------------------------------
// Physics loop
// ---------------------------------------------------------------------------
function physicsLoop() {
    loopScheduled = false;
    if (!running) return;

    const n = params.autoSteps ? batch : params.stepsPerFrame;
    const target = params.inletVelocity * govScale;
    // Soft start / smooth retargeting: approach the target over ~RAMP_STEPS
    const maxDelta = (Math.max(params.inletVelocity, 0.01) / RAMP_STEPS) * n;
    if (uEff < target) uEff = Math.min(target, uEff + maxDelta);
    else uEff = Math.max(target, uEff - maxDelta);

    const t0 = performance.now();
    const status = M._step_batch(n, uEff);
    const dt = performance.now() - t0;
    totalSteps += n;
    rateSteps += n;

    stepMs = 0.8 * stepMs + 0.2 * (dt / n);
    if (params.autoSteps) {
        batch = Math.max(1, Math.min(200, Math.round(TARGET_BATCH_MS / Math.max(stepMs, 0.01))));
    }

    if (status !== 0) {
        recoverFromDivergence();
        schedule();
        return;
    }

    // Peak-local-Mach governor: throttle the inlet before compressibility
    // errors collapse the solution, release slowly once safe again.
    const peakMach = M._get_max_speed() / CS;
    if (peakMach > LOCAL_MACH_THROTTLE) govScale = Math.max(0.2, govScale * 0.96);
    else if (peakMach < LOCAL_MACH_RELEASE && govScale < 1) govScale = Math.min(1, govScale * 1.004);

    const now = performance.now();
    if (now - rateT0 >= 500) {
        stepsPerSecond = rateSteps * 1000 / (now - rateT0);
        rateSteps = 0;
        rateT0 = now;
    }

    publishFrame(n);
    schedule();
}

function schedule() {
    if (running && !loopScheduled) {
        loopScheduled = true;
        setTimeout(physicsLoop, 0);
    }
}

function recoverFromDivergence() {
    M._init_engine(NX, NY, 0, threads);   // keeps the body, restarts the flow from rest
    applyRelaxation();
    uEff = 0;
    govScale = Math.max(0.2, govScale * 0.7);
    post({ type: 'diverged', govScale });
    publishFrame(0);
}

function telemetry(n) {
    return {
        steps: totalSteps,
        batch: n,
        stepsPerSecond: running ? stepsPerSecond : 0,
        mlups: running ? stepsPerSecond * N / 1e6 : 0,
        forceX: M._get_force_x(),
        forceY: M._get_force_y(),
        maxSpeed: M._get_max_speed(),
        mass: M._get_mass() / N,
        uEff,
        govScale
    };
}

function publishFrame(n) {
    const ptr = M._get_display_ptr();
    const msg = Object.assign({ type: 'frame', nx: NX, ny: NY }, telemetry(n));

    if (shared) {
        const buf = heap();
        if (buf !== lastPostedBuffer) {          // first frame or memory growth
            msg.memory = buf;
            lastPostedBuffer = buf;
        }
        msg.ptr = ptr;
        post(msg);
        return;
    }

    // Fallback: copy into a recycled transferable buffer. Backpressure: if the
    // renderer still holds every buffer, send telemetry only.
    let out = bufferPool.pop();
    if (!out) {
        if (poolOutstanding >= MAX_POOL) { msg.type = 'stats'; post(msg); return; }
        out = new ArrayBuffer(3 * N * 4);
    }
    poolOutstanding++;
    new Float32Array(out).set(new Float32Array(heap(), ptr, 3 * N));
    msg.field = out;
    post(msg, [out]);
}

// ---------------------------------------------------------------------------
// Messages from the main thread
// ---------------------------------------------------------------------------
self.onmessage = (e) => {
    const msg = e.data;
    switch (msg.type) {
        case 'init':
            NX = msg.nx; NY = msg.ny; N = NX * NY;
            Object.assign(params, msg.params || {});
            try {
                loadEngine(msg);
            } catch (err) {
                post({ type: 'error', fatal: true, message: 'Could not load the Wasm engine (' + err.message + '). Run ./build.sh first.' });
            }
            break;

        case 'start':
            if (M && !running) { running = true; rateSteps = 0; rateT0 = performance.now(); schedule(); }
            break;

        case 'stop':
            running = false;
            if (M) publishFrame(0);
            break;

        case 'step_once':
            if (M && !running) {
                const n = params.stepsPerFrame;
                if (uEff === 0) uEff = Math.min(params.inletVelocity * govScale, params.inletVelocity * 0.25);
                if (M._step_batch(n, uEff) !== 0) recoverFromDivergence();
                totalSteps += n;
                publishFrame(n);
            }
            break;

        case 'set_params': {
            const prevU = params.inletVelocity;
            Object.assign(params, msg.params);
            if (params.inletVelocity !== prevU) govScale = 1;   // user changed the target: re-evaluate
            if (M) applyRelaxation();
            break;
        }

        case 'set_geometry':
            if (M) setGeometry(msg.spec);
            break;

        case 'reset':
            if (M) {
                M._init_engine(NX, NY, 0, threads);
                applyRelaxation();
                uEff = 0;
                govScale = 1;
                totalSteps = 0;
                publishFrame(0);
            }
            post({ type: 'reset_done' });
            break;

        case 'recycle':
            poolOutstanding = Math.max(0, poolOutstanding - 1);
            if (msg.buffer && msg.buffer.byteLength === 3 * N * 4 && bufferPool.length < MAX_POOL) {
                bufferPool.push(msg.buffer);
            }
            break;
    }
};

})();
}
