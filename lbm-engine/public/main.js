// ===========================================================================
// main.js — WebGL 2.0 renderer, UI state machine and telemetry
// ===========================================================================
// * Field data (ux, uy, rho-1) arrives from the worker either as a pointer
//   into the shared Wasm heap (SharedArrayBuffer, zero-copy) or as a
//   transferred ArrayBuffer. It is uploaded once per new physics frame as an
//   RGB32F data texture; drawing runs on requestAnimationFrame.
// * The fragment shader maps speed / vorticity / pressure through
//   high-contrast colour ramps. Smoke tracers are advected on the CPU and
//   drawn as GL points. No Canvas 2D anywhere.
// * The state machine links inlet velocity and viscosity (Mach + τ guards)
//   and batches all DOM telemetry writes into one rAF callback.
// ===========================================================================
'use strict';

const NX = 1024, NY = 512;
const CS = 1 / Math.sqrt(3);
const MACH_LIMIT = 0.3;                       // inlet Mach ceiling (brief §7)
const U_MAX = MACH_LIMIT * CS * 0.98;         // ≈ 0.170 lattice units
const NU_MIN_ABS = 2e-4, NU_MAX = 0.1;

// Minimum stable viscosity for a given inlet speed (measured on 1024×512
// with Bouzidi walls; LES adds eddy viscosity so allows ~3× lower ν).
function nuMin(u, les) {
    return Math.max(NU_MIN_ABS, (les ? 0.012 : 0.036) * u);
}

// ===========================================================================
// Shaders
// ===========================================================================
const FIELD_VS = `#version 300 es
out vec2 vUV;
void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    vUV = (p + 1.0) * 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}`;

const FIELD_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uField;     // RGB32F: ux, uy, rho - 1
uniform sampler2D uSolid;     // R8 mask
uniform int   uMode;          // 0 speed, 1 vorticity, 2 pressure
uniform float uU;             // free-stream speed (normalization)
uniform float uL;             // reference length (cells)
uniform vec2  uGrid;          // (NX, NY)

// Speed: deep navy → blue → cyan → green → yellow → orange → white-hot
vec3 speedRamp(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec3 c0 = vec3(0.020, 0.024, 0.060);
    const vec3 c1 = vec3(0.040, 0.180, 0.520);
    const vec3 c2 = vec3(0.000, 0.700, 0.950);
    const vec3 c3 = vec3(0.250, 0.950, 0.450);
    const vec3 c4 = vec3(1.000, 0.850, 0.150);
    const vec3 c5 = vec3(1.000, 0.450, 0.080);
    const vec3 c6 = vec3(1.000, 0.960, 0.900);
    float s = t * 6.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    if (s < 4.0) return mix(c3, c4, s - 3.0);
    if (s < 5.0) return mix(c4, c5, s - 4.0);
    return mix(c5, c6, s - 5.0);
}

// Diverging: cool blue ← neutral dark gray → warm orange
vec3 divergingRamp(float v) {
    v = clamp(v, -1.0, 1.0);
    const vec3 cool = vec3(0.306, 0.659, 1.000);   // #4ea8ff
    const vec3 mid  = vec3(0.090, 0.098, 0.118);
    const vec3 warm = vec3(1.000, 0.541, 0.298);   // #ff8a4c
    float a = pow(abs(v), 0.75);
    return v < 0.0 ? mix(mid, cool, a) : mix(mid, warm, a);
}

float solidAt(ivec2 p) {
    p = clamp(p, ivec2(0), ivec2(uGrid) - 1);
    return texelFetch(uSolid, p, 0).r;
}

vec2 velAt(ivec2 p) {
    p = clamp(p, ivec2(0), ivec2(uGrid) - 1);
    return texelFetch(uField, p, 0).xy;
}

void main() {
    ivec2 cell = ivec2(vUV * uGrid);
    if (solidAt(cell) > 0.5) {
        // Body: charcoal with a lit rim on cells that touch fluid
        float edge = 4.0 - solidAt(cell + ivec2(1, 0)) - solidAt(cell + ivec2(-1, 0))
                         - solidAt(cell + ivec2(0, 1)) - solidAt(cell + ivec2(0, -1));
        vec3 body = vec3(0.13, 0.135, 0.15);
        fragColor = vec4(mix(body, vec3(0.62, 0.66, 0.72), min(edge, 1.0) * 0.85), 1.0);
        return;
    }

    vec3 f = texture(uField, vUV).rgb;
    vec3 color;
    if (uMode == 0) {
        color = speedRamp(length(f.xy) / (1.8 * uU));
    } else if (uMode == 1) {
        // Vorticity ω = ∂uy/∂x − ∂ux/∂y by central differences
        float w = 0.5 * ((velAt(cell + ivec2(1, 0)).y - velAt(cell - ivec2(1, 0)).y)
                       - (velAt(cell + ivec2(0, 1)).x - velAt(cell - ivec2(0, 1)).x));
        color = divergingRamp(w * uL / (uU * 8.0));          // ±8 ωL/U∞
    } else {
        float cp = (f.z / 3.0) / (0.5 * uU * uU);              // Cp = Δp / ½ρU²
        color = divergingRamp(cp / 1.5);                       // ±1.5
    }
    fragColor = vec4(color, 1.0);
}`;

const POINT_VS = `#version 300 es
layout(location = 0) in vec2 aPos;    // lattice coordinates
uniform vec2 uGrid;
uniform float uSize;
void main() {
    gl_Position = vec4((aPos + 0.5) / uGrid * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = uSize;
}`;

const POINT_FS = `#version 300 es
precision mediump float;
uniform vec4 uColor;
out vec4 fragColor;
void main() {
    float a = smoothstep(0.5, 0.15, length(gl_PointCoord - 0.5));
    fragColor = vec4(uColor.rgb, uColor.a * a);
}`;

// CSS gradients for the colour bar (same stops as the shader ramps)
const SPEED_STOPS = ['#05060f', '#0a2e85', '#00b3f2', '#40f273', '#ffd926', '#ff7314', '#fff5e6'];
const DIVERGING_STOPS = ['#4ea8ff', '#2d4466', '#17191e', '#66392a', '#ff8a4c'];

// ===========================================================================
// Renderer
// ===========================================================================
class Renderer {
    constructor(canvas) {
        this.canvas = canvas;
        const gl = canvas.getContext('webgl2', {
            antialias: false, alpha: false, depth: false, stencil: false,
            preserveDrawingBuffer: false, powerPreference: 'high-performance'
        });
        if (!gl) throw new Error('WebGL 2.0 is not available in this browser.');
        this.gl = gl;

        // Linear filtering of 32-bit float textures is an extension
        this.floatLinear = !!gl.getExtension('OES_texture_float_linear');

        this.fieldProg = this._program(FIELD_VS, FIELD_FS);
        this.pointProg = this._program(POINT_VS, POINT_FS);
        this.u = {};
        for (const n of ['uField', 'uSolid', 'uMode', 'uU', 'uL', 'uGrid']) this.u[n] = gl.getUniformLocation(this.fieldProg, n);
        this.pu = {};
        for (const n of ['uGrid', 'uSize', 'uColor']) this.pu[n] = gl.getUniformLocation(this.pointProg, n);

        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        this.fieldTex = this._texture(this.floatLinear ? gl.LINEAR : gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB32F, NX, NY, 0, gl.RGB, gl.FLOAT, null);
        this.solidTex = this._texture(gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, NX, NY, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(NX * NY));

        this.emptyVao = gl.createVertexArray();
        this.pointVao = gl.createVertexArray();
        this.pointBuf = gl.createBuffer();
        gl.bindVertexArray(this.pointVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);

        this.view = { x: 0, y: 0, w: 1, h: 1, dpr: 1 };
        this.resize();
    }

    _texture(filter) {
        const gl = this.gl;
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return t;
    }

    _program(vs, fs) {
        const gl = this.gl;
        const compile = (type, src) => {
            const s = gl.createShader(type);
            gl.shaderSource(s, src);
            gl.compileShader(s);
            if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader compile failed: ' + gl.getShaderInfoLog(s));
            return s;
        };
        const p = gl.createProgram();
        const v = compile(gl.VERTEX_SHADER, vs), f = compile(gl.FRAGMENT_SHADER, fs);
        gl.attachShader(p, v); gl.attachShader(p, f);
        gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('Program link failed: ' + gl.getProgramInfoLog(p));
        gl.deleteShader(v); gl.deleteShader(f);
        return p;
    }

    // Fit the 2:1 lattice into the canvas, letterboxed, aspect preserved
    resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
        }
        const scale = Math.min(w / NX, h / NY);
        const vw = Math.round(NX * scale), vh = Math.round(NY * scale);
        this.view = { x: Math.floor((w - vw) / 2), y: Math.floor((h - vh) / 2), w: vw, h: vh, dpr };
        document.documentElement.style.setProperty('--tunnel-h', (vh / dpr) + 'px');
        return this.view;
    }

    uploadField(data) {
        const gl = this.gl;
        gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, NX, NY, gl.RGB, gl.FLOAT, data);
    }

    uploadSolid(mask) {
        const gl = this.gl;
        const scaled = new Uint8Array(NX * NY);
        for (let i = 0; i < scaled.length; i++) scaled[i] = mask[i] ? 255 : 0;
        gl.bindTexture(gl.TEXTURE_2D, this.solidTex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, NX, NY, gl.RED, gl.UNSIGNED_BYTE, scaled);
    }

    draw(mode, U, L, particles, particleCount) {
        const gl = this.gl;
        const v = this.view;
        gl.disable(gl.BLEND);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.clearColor(0.016, 0.016, 0.024, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.viewport(v.x, v.y, v.w, v.h);

        gl.useProgram(this.fieldProg);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.solidTex);
        gl.uniform1i(this.u.uField, 0);
        gl.uniform1i(this.u.uSolid, 1);
        gl.uniform1i(this.u.uMode, mode);
        gl.uniform1f(this.u.uU, Math.max(U, 0.004));
        gl.uniform1f(this.u.uL, L);
        gl.uniform2f(this.u.uGrid, NX, NY);
        gl.bindVertexArray(this.emptyVao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        if (particles && particleCount > 0) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
            gl.useProgram(this.pointProg);
            gl.uniform2f(this.pu.uGrid, NX, NY);
            gl.uniform1f(this.pu.uSize, Math.max(1.5, 2.0 * v.w / NX));
            gl.uniform4f(this.pu.uColor, 0.92, 0.95, 1.0, mode === 0 ? 0.35 : 0.55);
            gl.bindVertexArray(this.pointVao);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
            gl.bufferData(gl.ARRAY_BUFFER, particles, gl.STREAM_DRAW);
            gl.drawArrays(gl.POINTS, 0, particleCount);
        }
        gl.bindVertexArray(null);
    }
}

// ===========================================================================
// Smoke tracers: streaklines released from a rake at the inlet
// ===========================================================================
class Smoke {
    constructor(capacity, emitters) {
        this.cap = capacity;
        this.pos = new Float32Array(capacity * 2).fill(-100);
        this.head = 0;
        this.emitY = [];
        for (let k = 0; k < emitters; k++) this.emitY.push((k + 0.5) * NY / emitters);
        this.travel = 0;
    }

    clear() { this.pos.fill(-100); this.travel = 0; }

    // field: Float32Array [ux, uy, p] per cell; steps: lattice steps elapsed
    // U: free-stream speed; a puff is released every SPACING cells of travel
    advance(field, solid, steps, U) {
        if (!field || steps <= 0) return;
        const P = this.pos;
        this.travel += U * steps;
        if (this.travel >= Smoke.SPACING) {
            this.travel %= Smoke.SPACING;
            for (const y of this.emitY) {
                if (solid && solid[(y | 0) * NX + 1]) continue;
                P[2 * this.head] = 1.0;
                P[2 * this.head + 1] = y + (Math.random() - 0.5) * 0.6;
                this.head = (this.head + 1) % this.cap;
            }
        }
        const sub = Math.max(1, Math.min(8, Math.ceil(steps * 0.2)));
        const k = steps / sub;
        for (let i = 0; i < this.cap; i++) {
            let x = P[2 * i], y = P[2 * i + 1];
            if (x < 0) continue;
            for (let s = 0; s < sub; s++) {
                const xi = x | 0, yi = y | 0;
                if (xi < 0 || yi < 0 || xi >= NX - 1 || yi >= NY - 1) { x = -100; break; }
                const fx = x - xi, fy = y - yi;
                const i00 = (yi * NX + xi) * 3, i10 = i00 + 3, i01 = i00 + NX * 3, i11 = i01 + 3;
                const ux = (field[i00] * (1 - fx) + field[i10] * fx) * (1 - fy) + (field[i01] * (1 - fx) + field[i11] * fx) * fy;
                const uy = (field[i00 + 1] * (1 - fx) + field[i10 + 1] * fx) * (1 - fy) + (field[i01 + 1] * (1 - fx) + field[i11 + 1] * fx) * fy;
                x += ux * k; y += uy * k;
                if (x < 0 || y < 0 || x >= NX - 1 || y >= NY - 1 || (solid && solid[(y | 0) * NX + (x | 0)])) { x = -100; break; }
            }
            P[2 * i] = x; P[2 * i + 1] = y;
        }
    }
}
Smoke.SPACING = 3.0;   // cells between puffs: 44 rakes × 1024/3 ≈ 15k live particles

// ===========================================================================
// Sparkline: inline SVG, one series, hover readout (one axis per chart)
// ===========================================================================
class Sparkline {
    constructor(svg, readout, capacity) {
        this.svg = svg;
        this.readout = readout;
        this.cap = capacity;
        this.data = [];
        this.line = svg.querySelector('.spark-line');
        this.zero = svg.querySelector('.spark-zero');
        this.dot = svg.querySelector('.spark-dot');
        this.hoverIdx = -1;
        svg.addEventListener('pointermove', (e) => {
            const r = svg.getBoundingClientRect();
            const t = (e.clientX - r.left) / r.width;
            this.hoverIdx = Math.round(t * (this.cap - 1)) - (this.cap - this.data.length);
            this.render();
        });
        svg.addEventListener('pointerleave', () => { this.hoverIdx = -1; this.render(); });
    }
    push(v) {
        this.data.push(v);
        if (this.data.length > this.cap) this.data.shift();
    }
    clear() { this.data = []; this.render(); }
    render() {
        const W = 100, H = 28, d = this.data;
        if (d.length < 2) {
            this.line.setAttribute('points', '');
            this.dot.setAttribute('r', 0);
            this.zero.style.display = 'none';
            this.readout.textContent = 'waiting for flow…';
            return;
        }
        let lo = Infinity, hi = -Infinity;
        for (const v of d) { if (v < lo) lo = v; if (v > hi) hi = v; }
        const dLo = lo, dHi = hi;
        if (hi - lo < 1e-6) { hi += 0.5e-6; lo -= 0.5e-6; }
        const pad = (hi - lo) * 0.12; lo -= pad; hi += pad;
        const off = this.cap - d.length;
        const X = (i) => ((i + off) / (this.cap - 1)) * W;
        const Y = (v) => H - ((v - lo) / (hi - lo)) * H;
        let pts = '';
        for (let i = 0; i < d.length; i++) pts += X(i).toFixed(2) + ',' + Y(d[i]).toFixed(2) + ' ';
        this.line.setAttribute('points', pts);
        if (lo < 0 && hi > 0) {
            this.zero.setAttribute('y1', Y(0)); this.zero.setAttribute('y2', Y(0));
            this.zero.style.display = '';
        } else this.zero.style.display = 'none';
        const h = this.hoverIdx >= 0 && this.hoverIdx < d.length ? this.hoverIdx : -1;
        if (h >= 0) {
            this.dot.setAttribute('cx', X(h)); this.dot.setAttribute('cy', Y(d[h])); this.dot.setAttribute('r', 2.4);
            this.readout.textContent = `${d[h].toFixed(3)} · ${d.length - 1 - h} frames ago`;
        } else {
            this.dot.setAttribute('r', 0);
            this.readout.textContent = `range ${dLo.toFixed(3)} … ${dHi.toFixed(3)}`;
        }
    }
}

// ===========================================================================
// Application state machine
// ===========================================================================
const $ = (id) => document.getElementById(id);

class WindTunnelApp {
    constructor() {
        this.state = 'loading';            // loading → paused ⇄ running ; error
        this.params = {
            inletVelocity: 0.06,
            viscosity: 0.0012,
            smagorinsky: 0.12,
            autoSteps: true,
            stepsPerFrame: 10
        };
        this.les = true;
        this.mode = 0;
        this.smokeOn = true;
        this.body = { profile: 'sportscar', size: 1, aoa: 0, ground: null, custom: null };
        this.refLength = 96;
        this.solid = null;

        this.sab = null;
        this.pendingPtr = -1;
        this.pendingField = null;     // transferred ArrayBuffer awaiting upload
        this.fieldBuf = null;         // buffer currently backing this.field
        this.field = null;            // latest field (used by smoke tracers)
        this.staging = new Float32Array(NX * NY * 3);
        this.lastSteps = 0;
        this.renderSteps = 0;
        this.tele = null;
        this.cdEma = null; this.clEma = null;

        this.canvas = $('lbm-canvas');
        try {
            this.renderer = new Renderer(this.canvas);
        } catch (err) {
            this._fatal(err.message);
            return;
        }
        this.smoke = new Smoke(20000, 44);
        this.sparkCd = new Sparkline($('spark-cd'), $('spark-cd-readout'), 240);
        this.sparkCl = new Sparkline($('spark-cl'), $('spark-cl-readout'), 240);

        this.fps = 0; this.frames = 0; this.fpsT0 = performance.now();
        this._bindUI();
        this._setState('loading');
        this._startWorker();
        requestAnimationFrame((t) => this._frame(t));
    }

    // -----------------------------------------------------------------------
    // Worker plumbing
    // -----------------------------------------------------------------------
    _startWorker() {
        this.worker = new Worker('worker.js');
        this.worker.onerror = (e) => this._fatal('Worker failed: ' + (e.message || 'unknown error'));
        this.worker.onmessage = (e) => this._onMessage(e.data);
        const threads = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
        this.worker.postMessage({ type: 'init', nx: NX, ny: NY, threads, params: this.params });
    }

    _onMessage(msg) {
        switch (msg.type) {
            case 'ready':
                $('engine-mode').textContent = msg.shared
                    ? `Wasm SIMD · ${msg.threads} threads · SharedArrayBuffer`
                    : `Wasm SIMD · 1 thread · transferable buffers${msg.isolated ? '' : ' (page not cross-origin isolated)'}`;
                this._setState('paused');
                this._sendParams();
                this._sendBody();
                break;
            case 'geometry':
                this.solid = new Uint8Array(msg.solidMask);
                this.renderer.uploadSolid(this.solid);
                this.refLength = msg.refLength;
                this.smoke.clear();
                this.sparkCd.clear(); this.sparkCl.clear();
                this.cdEma = this.clEma = null;
                $('body-info').textContent = `${msg.solidCount.toLocaleString()} solid cells · ${msg.links.toLocaleString()} Bouzidi links · L = ${msg.refLength.toFixed(0)} cells`;
                this._updateDerived();
                this._teleDirty = true;
                break;
            case 'frame':
            case 'stats':
                if (msg.memory) this.sab = msg.memory;
                if (msg.type === 'frame') {
                    if (msg.field) {
                        if (this.pendingField) this._recycle(this.pendingField);
                        this.pendingField = msg.field;
                    } else if (msg.ptr !== undefined) {
                        this.pendingPtr = msg.ptr;
                    }
                }
                this._onTelemetry(msg);
                break;
            case 'diverged':
                this._toast('Solver diverged. The flow restarted from rest and the governor lowered the inlet speed; raise ν or reduce the inlet velocity.', 'warn');
                this.smoke.clear();
                break;
            case 'error':
                if (msg.fatal) this._fatal(msg.message); else this._toast(msg.message, 'error');
                break;
        }
    }

    _recycle(buf) {
        if (buf && buf.byteLength) this.worker.postMessage({ type: 'recycle', buffer: buf }, [buf]);
    }

    _sendParams() {
        this.params.smagorinsky = this.les ? 0.12 : 0;
        if (this.worker) this.worker.postMessage({ type: 'set_params', params: Object.assign({}, this.params) });
        this._updateDerived();
    }

    _sendBody() {
        const spec = { profile: this.body.profile, size: this.body.size, aoa: this.body.aoa, ground: this.body.ground };
        if (this.body.profile === 'custom') spec.custom = this.body.custom;
        this.worker.postMessage({ type: 'set_geometry', spec });
    }

    // -----------------------------------------------------------------------
    // Telemetry (DOM writes are batched into the rAF callback)
    // -----------------------------------------------------------------------
    _onTelemetry(t) {
        this.tele = t;
        this.lastSteps = t.steps;
        const U = t.uEff;
        if (t.batch > 0 && U > 0.2 * this.params.inletVelocity) {
            const q = 0.5 * U * U * this.refLength;      // ½ ρ U² L, ρ = 1
            const cd = t.forceX / q, cl = t.forceY / q;
            if (Number.isFinite(cd) && Number.isFinite(cl)) {
                this.cdEma = this.cdEma === null ? cd : this.cdEma + 0.04 * (cd - this.cdEma);
                this.clEma = this.clEma === null ? cl : this.clEma + 0.04 * (cl - this.clEma);
                this.sparkCd.push(cd); this.sparkCl.push(cl);
                this._sparkDirty = true;
            }
        }
        this._teleDirty = true;
    }

    _writeTelemetry() {
        const t = this.tele;
        $('fps-value').textContent = this.fps.toFixed(0);
        if (t) {
            $('sps-value').textContent = t.stepsPerSecond > 0 ? t.stepsPerSecond.toFixed(0) : '—';
            $('mlups-value').textContent = t.mlups > 0 ? t.mlups.toFixed(0) : '—';
            $('steps-total').textContent = t.steps.toLocaleString();
            const peakMa = t.maxSpeed / CS;
            $('peak-mach-value').textContent = peakMa.toFixed(3);
            $('peak-mach-row').classList.toggle('warn', peakMa > 0.33);
            $('cd-value').textContent = this.cdEma === null ? '—' : this.cdEma.toFixed(3);
            $('cl-value').textContent = this.clEma === null ? '—' : this.clEma.toFixed(3);
            const target = this.params.inletVelocity * t.govScale;
            const ramping = this.state === 'running' && t.uEff < target * 0.995;
            const throttled = t.govScale < 0.995;
            const gov = $('governor');
            gov.dataset.state = throttled ? 'throttled' : ramping ? 'ramping' : 'nominal';
            gov.querySelector('.gov-text').textContent = throttled
                ? `Inlet throttled to ${(t.govScale * 100).toFixed(0)}% · peak local Ma ${peakMa.toFixed(2)}`
                : ramping ? `Soft start · inlet at ${(100 * t.uEff / this.params.inletVelocity).toFixed(0)}%`
                : 'Governor nominal';
        }
        if (this._sparkDirty) { this.sparkCd.render(); this.sparkCl.render(); this._sparkDirty = false; }
    }

    // -----------------------------------------------------------------------
    // Render loop
    // -----------------------------------------------------------------------
    _frame(now) {
        requestAnimationFrame((t) => this._frame(t));
        if (!this.renderer || this.state === 'error') return;

        let fresh = false;
        if (this.pendingField) {
            const f = new Float32Array(this.pendingField);
            this.renderer.uploadField(f);
            if (this.fieldBuf) this._recycle(this.fieldBuf);
            this.fieldBuf = this.pendingField;
            this.field = f;
            this.pendingField = null;
            fresh = true;
        } else if (this.pendingPtr >= 0 && this.sab) {
            // WebGL rejects SharedArrayBuffer-backed views: one memcpy to staging
            this.staging.set(new Float32Array(this.sab, this.pendingPtr, NX * NY * 3));
            this.renderer.uploadField(this.staging);
            this.field = this.staging;
            this.pendingPtr = -1;
            fresh = true;
        }

        // Smoke advances by exactly as many lattice steps as the physics took
        if (fresh) {
            const dSteps = this.lastSteps - this.renderSteps;
            if (this.smokeOn && dSteps > 0 && dSteps < 2000) this.smoke.advance(this.field, this.solid, dSteps, this.tele ? Math.max(this.tele.uEff, 0.005) : this.params.inletVelocity);
            this.renderSteps = this.lastSteps;
        }

        const U = this.tele && this.tele.uEff > 0.004 ? this.tele.uEff : this.params.inletVelocity;
        this.renderer.draw(this.mode, U, this.refLength, this.smokeOn ? this.smoke.pos : null, this.smoke.cap);

        this.frames++;
        if (now - this.fpsT0 >= 500) {
            this.fps = this.frames * 1000 / (now - this.fpsT0);
            this.frames = 0; this.fpsT0 = now;
            this._teleDirty = true;
        }
        if (this._teleDirty) { this._writeTelemetry(); this._teleDirty = false; }
    }

    // -----------------------------------------------------------------------
    // State + derived quantities
    // -----------------------------------------------------------------------
    _setState(s) {
        this.state = s;
        $('status-dot').dataset.state = s;
        $('status-text').textContent = { loading: 'Loading engine…', paused: 'Paused', running: 'Running', error: 'Error' }[s];
        const play = $('play-btn');
        play.disabled = s === 'loading' || s === 'error';
        play.setAttribute('aria-pressed', String(s === 'running'));
        play.querySelector('.label').textContent = s === 'running' ? 'Pause' : 'Run';
        play.querySelector('.icon').textContent = s === 'running' ? '❚❚' : '▶';
        $('step-btn').disabled = s !== 'paused';
        $('reset-btn').disabled = s === 'loading' || s === 'error';
    }

    _updateDerived() {
        const u = this.params.inletVelocity, nu = this.params.viscosity;
        $('velocity-value').textContent = u.toFixed(3);
        $('mach-value').textContent = 'Ma ' + (u / CS).toFixed(3);
        $('viscosity-value').textContent = nu < 0.001 ? nu.toExponential(1) : nu.toFixed(4);
        $('tau-value').textContent = 'τ ' + (3 * nu + 0.5).toFixed(4);
        const re = u * this.refLength / nu;
        $('re-value').textContent = re >= 1e4 ? (re / 1000).toFixed(1) + 'k' : re.toFixed(0);
        $('mach-inlet-value').textContent = (u / CS).toFixed(3);
        $('mach-inlet-row').classList.toggle('warn', u / CS > 0.25);
    }

    // Velocity ↔ viscosity link: Ma_inlet ≤ 0.3 and ν ≥ ν_min(u)
    _setVelocity(v) {
        v = Math.min(Math.max(v, 0.005), U_MAX);
        this.params.inletVelocity = v;
        const floor = nuMin(v, this.les);
        if (this.params.viscosity < floor) {
            this.params.viscosity = floor;
            this._syncViscositySlider();
            this._flash('viscosity-value');
            this._hint(`ν raised to ${floor.toExponential(1)} to keep τ stable at this speed`);
        }
        this._sendParams();
    }

    _setViscosity(nu) {
        const floor = nuMin(this.params.inletVelocity, this.les);
        if (nu < floor) {
            nu = floor;
            this._flash('viscosity-value');
            this._hint(`ν floor is ${floor.toExponential(1)} at this inlet speed${this.les ? '' : ' (enable LES to go lower)'}`);
        }
        this.params.viscosity = Math.min(nu, NU_MAX);
        this._syncViscositySlider();
        this._sendParams();
    }

    _hint(text) {
        $('nu-hint').textContent = text;
        clearTimeout(this._hintT);
        this._hintT = setTimeout(() => { $('nu-hint').textContent = ''; }, 3000);
    }

    _syncViscositySlider() {
        const s = $('viscosity-slider');
        s.value = (Math.log10(this.params.viscosity) + 4) / 3 * 1000;   // log scale 1e-4 … 1e-1
        s.setAttribute('aria-valuetext', 'ν = ' + this.params.viscosity.toPrecision(2));
    }

    _flash(id) {
        const el = $(id);
        el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
    }

    // -----------------------------------------------------------------------
    // UI wiring
    // -----------------------------------------------------------------------
    _bindUI() {
        const sel = $('profile-select');
        for (const [key, p] of Object.entries(LBMGeometry.PROFILES)) {
            const o = document.createElement('option');
            o.value = key; o.textContent = p.label;
            sel.insertBefore(o, sel.querySelector('option[value="custom"]'));
        }
        sel.value = this.body.profile;
        sel.addEventListener('change', () => {
            this.body.profile = sel.value;
            this.body.ground = null;
            this._syncGroundToggle();
            this._sendBody();
        });

        const debounce = (fn, ms) => { let t; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; };
        const sendBodySoon = debounce(() => this._sendBody(), 120);

        $('size-slider').addEventListener('input', (e) => {
            this.body.size = parseFloat(e.target.value);
            $('size-value').textContent = '×' + this.body.size.toFixed(2);
            sendBodySoon();
        });
        $('aoa-slider').addEventListener('input', (e) => {
            this.body.aoa = parseFloat(e.target.value);
            $('aoa-value').textContent = (this.body.aoa > 0 ? '+' : '') + this.body.aoa.toFixed(0) + '°';
            sendBodySoon();
        });
        $('ground-toggle').addEventListener('change', (e) => {
            this.body.ground = e.target.checked;
            this._sendBody();
        });
        this._syncGroundToggle();

        const vel = $('velocity-slider');
        vel.max = U_MAX.toFixed(3);
        vel.value = this.params.inletVelocity;
        vel.addEventListener('input', () => {
            this._setVelocity(parseFloat(vel.value));
            vel.value = this.params.inletVelocity;
        });
        $('viscosity-slider').addEventListener('input', (e) => this._setViscosity(Math.pow(10, e.target.value / 1000 * 3 - 4)));
        this._syncViscositySlider();
        $('les-toggle').checked = this.les;
        $('les-toggle').addEventListener('change', (e) => {
            this.les = e.target.checked;
            this._setViscosity(this.params.viscosity);   // re-check the floor
        });

        document.querySelectorAll('[data-field]').forEach((b) => b.addEventListener('click', () => this._setMode(+b.dataset.field)));
        $('smoke-toggle').checked = this.smokeOn;
        $('smoke-toggle').addEventListener('change', (e) => { this.smokeOn = e.target.checked; this.smoke.clear(); });
        this._setMode(0);

        $('auto-toggle').checked = this.params.autoSteps;
        $('steps-slider').disabled = this.params.autoSteps;
        $('auto-toggle').addEventListener('change', (e) => {
            this.params.autoSteps = e.target.checked;
            $('steps-slider').disabled = this.params.autoSteps;
            this._sendParams();
        });
        $('steps-slider').addEventListener('input', (e) => {
            this.params.stepsPerFrame = parseInt(e.target.value, 10);
            $('steps-value').textContent = this.params.stepsPerFrame;
            this._sendParams();
        });

        $('play-btn').addEventListener('click', () => this.togglePlay());
        $('step-btn').addEventListener('click', () => { if (this.state === 'paused') this.worker.postMessage({ type: 'step_once' }); });
        $('reset-btn').addEventListener('click', () => this.reset());

        // SVG import: button, file picker, drag & drop anywhere
        const file = $('svg-file');
        $('import-btn').addEventListener('click', () => file.click());
        file.addEventListener('change', () => { if (file.files[0]) this._importSvg(file.files[0]); file.value = ''; });
        let depth = 0;
        const overlay = $('drop-overlay');
        const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');
        window.addEventListener('dragenter', (e) => { if (hasFiles(e)) { depth++; overlay.hidden = false; } });
        window.addEventListener('dragleave', (e) => { if (hasFiles(e)) { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; } });
        window.addEventListener('dragover', (e) => e.preventDefault());
        window.addEventListener('drop', (e) => {
            e.preventDefault(); depth = 0; overlay.hidden = true;
            const f = e.dataTransfer && e.dataTransfer.files[0];
            if (f) this._importSvg(f);
        });

        $('panels-btn').addEventListener('click', () => this._togglePanels());
        window.addEventListener('keydown', (e) => {
            if (e.metaKey || e.ctrlKey || e.altKey) return;
            const t = e.target;
            if (t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && !['range', 'checkbox'].includes(t.type))) return;
            if (e.key === ' ' && t.tagName === 'BUTTON') return;   // let buttons handle Space
            switch (e.key) {
                case ' ': e.preventDefault(); this.togglePlay(); break;
                case 'r': case 'R': this.reset(); break;
                case 's': case 'S': $('step-btn').click(); break;
                case '1': case '2': case '3': this._setMode(+e.key - 1); break;
                case 't': case 'T': $('smoke-toggle').click(); break;
                case 'h': case 'H': this._togglePanels(); break;
            }
        });

        window.addEventListener('resize', () => this.renderer.resize());
        if (window.ResizeObserver) new ResizeObserver(() => this.renderer.resize()).observe(this.canvas);
        this._updateDerived();
    }

    _syncGroundToggle() {
        const p = LBMGeometry.PROFILES[this.body.profile];
        const def = p ? !!p.ground : true;
        $('ground-toggle').checked = this.body.ground === null ? def : this.body.ground;
    }

    _setMode(m) {
        this.mode = m;
        document.querySelectorAll('[data-field]').forEach((b) => b.setAttribute('aria-checked', String(+b.dataset.field === m)));
        $('colorbar-ramp').style.background = `linear-gradient(to right, ${(m === 0 ? SPEED_STOPS : DIVERGING_STOPS).join(', ')})`;
        const [title, lo, mid, hi] = [
            ['Velocity magnitude  |u| / U∞', '0', '0.9', '1.8'],
            ['Vorticity  ω·L / U∞', '−8 clockwise', '0', '+8 counter-cw'],
            ['Pressure coefficient  Cp', '−1.5 suction', '0', '+1.5 stagnation']
        ][m];
        $('colorbar-title').textContent = title;
        $('colorbar-lo').textContent = lo;
        $('colorbar-mid').textContent = mid;
        $('colorbar-hi').textContent = hi;
    }

    _togglePanels() {
        const hidden = document.body.classList.toggle('panels-hidden');
        $('panels-btn').setAttribute('aria-pressed', String(hidden));
    }

    togglePlay() {
        if (this.state === 'paused') {
            this.worker.postMessage({ type: 'start' });
            this._setState('running');
        } else if (this.state === 'running') {
            this.worker.postMessage({ type: 'stop' });
            this._setState('paused');
        }
    }

    reset() {
        if (this.state === 'loading' || this.state === 'error') return;
        this.worker.postMessage({ type: 'reset' });
        this.smoke.clear();
        this.sparkCd.clear(); this.sparkCl.clear();
        this.cdEma = this.clEma = null;
        this.renderSteps = 0; this.lastSteps = 0;
        this._teleDirty = true;
    }

    async _importSvg(file) {
        if (!/svg/i.test(file.type) && !/\.svg$/i.test(file.name)) {
            this._toast(`“${file.name}” is not an SVG file.`, 'error');
            return;
        }
        if (this.state === 'loading' || this.state === 'error') {
            this._toast('Wait for the engine to finish loading before importing.', 'warn');
            return;
        }
        try {
            const shapes = LBMGeometry.parseSvgDocument(await file.text());
            this.body.custom = shapes;
            this.body.profile = 'custom';
            this.body.ground = null;
            const opt = $('profile-select').querySelector('option[value="custom"]');
            opt.disabled = false;
            opt.textContent = 'Imported: ' + file.name.replace(/\.svg$/i, '').slice(0, 28);
            $('profile-select').value = 'custom';
            this._syncGroundToggle();
            this._sendBody();
            this._toast(`Imported ${shapes.length} shape${shapes.length > 1 ? 's' : ''} from ${file.name}`, 'ok');
        } catch (err) {
            this._toast('SVG import failed: ' + err.message, 'error');
        }
    }

    _toast(text, kind) {
        const el = document.createElement('div');
        el.className = 'toast ' + (kind || '');
        el.setAttribute('role', kind === 'error' ? 'alert' : 'status');
        el.textContent = text;
        $('toasts').appendChild(el);
        setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 300); }, kind === 'error' ? 7000 : 4500);
    }

    _fatal(text) {
        this.state = 'error';
        if ($('status-dot')) $('status-dot').dataset.state = 'error';
        if ($('status-text')) $('status-text').textContent = 'Error';
        const el = $('fatal');
        el.hidden = false;
        el.querySelector('p').textContent = text;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new WindTunnelApp();
});
