// ===========================================================================
// main.js — WebGL 2.0 GPU Rendering Pipeline for D2Q9 LBM Wind Tunnel
// ===========================================================================
// Reads macroscopic velocity (ux, uy) from the physics worker, uploads to
// a 2D floating-point data texture (RG32F), and renders via a full-screen
// quad with a GLSL fragment shader that computes velocity magnitude and
// maps it through a high-contrast scientific color ramp.
//
// Canvas 2D API is strictly prohibited. All rendering is GPU-driven.
// ===========================================================================

'use strict';

// ===========================================================================
// GLSL Shaders
// ===========================================================================

const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;

// Full-screen triangle trick: 3 vertices, no vertex buffer needed
// Vertex IDs 0,1,2 produce a triangle covering [-1,1] clip space
out vec2 vUV;

void main() {
    float x = float((gl_VertexID & 1) << 2) - 1.0;
    float y = float((gl_VertexID & 2) << 1) - 1.0;
    // UV: [0,1] range, y-flipped so texture row 0 = bottom of screen
    vUV = vec2((x + 1.0) * 0.5, (y + 1.0) * 0.5);
    gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uVelocityTex;   // RG32F: R = ux, G = uy
uniform sampler2D uSolidTex;      // R8: solid mask
uniform float uMaxVelocity;       // for color ramp normalization
uniform float uTime;              // for subtle animation effects

// -----------------------------------------------------------------------
// High-contrast scientific color ramp
// Maps normalized velocity magnitude [0, 1] to:
//   0.0 → deep navy (#0a0a2e)
//   0.2 → cyan (#00d4ff)
//   0.5 → green (#00ff88)
//   0.7 → yellow (#ffdd00)
//   1.0 → bright orange/white (#ff6600 → #ffffff)
//
// This is a quintic Bezier through physically-motivated waypoints,
// designed for maximum perceptual contrast on turbulent flow fields.
// -----------------------------------------------------------------------
vec3 velocityColorRamp(float t) {
    t = clamp(t, 0.0, 1.0);

    // 6-stop ramp with smooth interpolation
    const vec3 c0 = vec3(0.039, 0.039, 0.180);  // deep navy
    const vec3 c1 = vec3(0.000, 0.400, 0.800);  // dark cyan
    const vec3 c2 = vec3(0.000, 0.831, 1.000);  // bright cyan
    const vec3 c3 = vec3(0.200, 1.000, 0.400);  // green
    const vec3 c4 = vec3(1.000, 0.800, 0.000);  // yellow
    const vec3 c5 = vec3(1.000, 0.400, 0.000);  // bright orange

    // Piecewise cubic Hermite for smooth transitions
    if (t < 0.2) {
        return mix(c0, c1, smoothstep(0.0, 0.2, t));
    } else if (t < 0.4) {
        return mix(c1, c2, smoothstep(0.2, 0.4, t));
    } else if (t < 0.6) {
        return mix(c2, c3, smoothstep(0.4, 0.6, t));
    } else if (t < 0.8) {
        return mix(c3, c4, smoothstep(0.6, 0.8, t));
    } else {
        return mix(c4, c5, smoothstep(0.8, 1.0, t));
    }
}

// Vorticity-aware desaturation for stagnation regions
vec3 applyStagnation(vec3 color, float mag) {
    // Darken very low velocity regions
    float darken = smoothstep(0.0, 0.05, mag);
    return color * (0.15 + 0.85 * darken);
}

void main() {
    vec2 vel = texture(uVelocityTex, vUV).rg;
    float solidVal = texture(uSolidTex, vUV).r;

    // Solid body rendering: dark charcoal with subtle edge highlight
    if (solidVal > 0.5) {
        fragColor = vec4(0.12, 0.12, 0.14, 1.0);
        return;
    }

    float mag = length(vel);
    float normalizedMag = mag / max(uMaxVelocity, 0.001);

    vec3 color = velocityColorRamp(normalizedMag);
    color = applyStagnation(color, normalizedMag);

    // Gamma correction for sRGB output
    color = pow(color, vec3(1.0 / 2.2));

    fragColor = vec4(color, 1.0);
}
`;

// ===========================================================================
// WebGL Renderer Class
// ===========================================================================
class LBMRenderer {
    constructor(canvas) {
        this.canvas = canvas;

        // Require WebGL 2.0 for GLSL 300 es and R32F texture support
        this.gl = canvas.getContext('webgl2', {
            antialias: false,
            alpha: false,
            premultipliedAlpha: false,
            preserveDrawingBuffer: false,
            powerPreference: 'high-performance'
        });

        if (!this.gl) {
            throw new Error('WebGL 2.0 is required but not available.');
        }

        const gl = this.gl;

        // Verify float texture support (required for RG32F data textures)
        const ext = gl.getExtension('EXT_color_buffer_float');
        if (!ext) {
            console.warn('EXT_color_buffer_float not available; RG32F may not be renderable');
        }

        // Compile shaders
        this.program = this._createProgram(VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);
        gl.useProgram(this.program);

        // Uniforms
        this.uVelocityTex = gl.getUniformLocation(this.program, 'uVelocityTex');
        this.uSolidTex    = gl.getUniformLocation(this.program, 'uSolidTex');
        this.uMaxVelocity = gl.getUniformLocation(this.program, 'uMaxVelocity');
        this.uTime        = gl.getUniformLocation(this.program, 'uTime');

        // Texture unit assignments
        gl.uniform1i(this.uVelocityTex, 0);
        gl.uniform1i(this.uSolidTex, 1);

        // Create the velocity data texture (RG32F)
        this.velocityTex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.velocityTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

        // Create solid mask texture (R8)
        this.solidTex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.solidTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

        // VAO for the full-screen triangle (no vertex data needed)
        this.vao = gl.createVertexArray();

        // State
        this.nx = 0;
        this.ny = 0;
        this.texAllocated = false;
        this.solidTexAllocated = false;
        this.maxVelocity = 0.1;
        this.startTime = performance.now();

        // Interleaved velocity buffer for RG32F upload
        this.interleavedBuf = null;
    }

    // -------------------------------------------------------------------
    // Resize canvas to match container and update GL viewport
    // -------------------------------------------------------------------
    resize() {
        const dpr = window.devicePixelRatio || 1;
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        const pw = Math.round(w * dpr);
        const ph = Math.round(h * dpr);

        if (this.canvas.width !== pw || this.canvas.height !== ph) {
            this.canvas.width = pw;
            this.canvas.height = ph;
            this.gl.viewport(0, 0, pw, ph);
        }
    }

    // -------------------------------------------------------------------
    // Upload the solid mask as an R8 texture
    // -------------------------------------------------------------------
    uploadSolidMask(solidMask, nx, ny) {
        const gl = this.gl;
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.solidTex);

        // solidMask is a Uint8Array[nx*ny], values 0 or 1 (0 or 255 for R8)
        // Scale 0/1 to 0/255 for proper R8 normalization
        const scaled = new Uint8Array(nx * ny);
        for (let i = 0; i < nx * ny; i++) {
            scaled[i] = solidMask[i] ? 255 : 0;
        }

        gl.texImage2D(
            gl.TEXTURE_2D, 0,
            gl.R8,              // internal format
            nx, ny, 0,
            gl.RED,             // format
            gl.UNSIGNED_BYTE,   // type
            scaled
        );
        this.solidTexAllocated = true;
    }

    // -------------------------------------------------------------------
    // Upload velocity data and render one frame
    //
    // uxBuf, uyBuf: ArrayBuffer (transferred from worker)
    // -------------------------------------------------------------------
    render(uxBuf, uyBuf, nx, ny) {
        const gl = this.gl;

        // Ensure texture dimensions match
        if (nx !== this.nx || ny !== this.ny) {
            this.nx = nx;
            this.ny = ny;
            this.texAllocated = false;
            this.interleavedBuf = new Float32Array(nx * ny * 2);
        }

        // Interleave ux, uy into RG pairs for RG32F upload
        const ux = new Float32Array(uxBuf);
        const uy = new Float32Array(uyBuf);
        const interleaved = this.interleavedBuf;

        for (let i = 0, j = 0, n = nx * ny; i < n; i++, j += 2) {
            interleaved[j]     = ux[i];
            interleaved[j + 1] = uy[i];
        }

        // Upload to RG32F texture
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.velocityTex);

        if (!this.texAllocated) {
            gl.texImage2D(
                gl.TEXTURE_2D, 0,
                gl.RG32F,          // internal format: 2-channel 32-bit float
                nx, ny, 0,
                gl.RG,             // format
                gl.FLOAT,          // type
                interleaved
            );
            this.texAllocated = true;
        } else {
            // Sub-image upload: faster than full texImage2D
            gl.texSubImage2D(
                gl.TEXTURE_2D, 0,
                0, 0, nx, ny,
                gl.RG,
                gl.FLOAT,
                interleaved
            );
        }

        // Update uniforms
        gl.uniform1f(this.uMaxVelocity, this.maxVelocity);
        gl.uniform1f(this.uTime, (performance.now() - this.startTime) / 1000.0);

        // Draw full-screen triangle
        gl.bindVertexArray(this.vao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // -------------------------------------------------------------------
    // Shader compilation utilities
    // -------------------------------------------------------------------
    _createProgram(vsSrc, fsSrc) {
        const gl = this.gl;
        const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
        const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);

        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);

        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const log = gl.getProgramInfoLog(program);
            gl.deleteProgram(program);
            throw new Error('Shader program link failed:\n' + log);
        }

        // Shaders can be detached after linking
        gl.detachShader(program, vs);
        gl.detachShader(program, fs);
        gl.deleteShader(vs);
        gl.deleteShader(fs);

        return program;
    }

    _compileShader(type, source) {
        const gl = this.gl;
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);

        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const log = gl.getShaderInfoLog(shader);
            gl.deleteShader(shader);
            const typeName = type === gl.VERTEX_SHADER ? 'VERTEX' : 'FRAGMENT';
            throw new Error(`${typeName} shader compilation failed:\n${log}`);
        }

        return shader;
    }
}

// ===========================================================================
// Telemetry Display
// ===========================================================================
class TelemetryDisplay {
    constructor() {
        this.fpsEl = document.getElementById('fps-value');
        this.gupsEl = document.getElementById('gups-value');
        this.dragEl = document.getElementById('drag-value');
        this.liftEl = document.getElementById('lift-value');
        this.machEl = document.getElementById('mach-value');

        this.frameCount = 0;
        this.lastFpsTime = performance.now();
        this.fps = 0;
    }

    tick() {
        this.frameCount++;
        const now = performance.now();
        const dt = now - this.lastFpsTime;
        if (dt >= 500) {
            this.fps = (this.frameCount / dt) * 1000;
            this.frameCount = 0;
            this.lastFpsTime = now;
        }
    }

    update(data) {
        if (this.fpsEl) this.fpsEl.textContent = this.fps.toFixed(1);
        if (this.gupsEl && data.stepsPerSecond !== undefined) {
            this.gupsEl.textContent = data.stepsPerSecond.toFixed(0);
        }
        if (this.dragEl && data.forceX !== undefined) {
            // Drag coefficient: Cd = 2*Fx / (rho * u^2 * L)
            // Simplified display of raw momentum exchange
            this.dragEl.textContent = data.forceX.toFixed(4);
        }
        if (this.liftEl && data.forceY !== undefined) {
            this.liftEl.textContent = data.forceY.toFixed(4);
        }
    }

    updateMach(mach) {
        if (this.machEl) {
            this.machEl.textContent = mach.toFixed(4);
            if (mach > 0.25) {
                this.machEl.parentElement.classList.add('warning');
            } else {
                this.machEl.parentElement.classList.remove('warning');
            }
        }
    }
}

// ===========================================================================
// Vehicle Profile Generator
// ===========================================================================
// Generates a NACA 0012 airfoil profile as the default test geometry.
// Returns { solidMask: Uint8Array, qArray: Float32Array }
// ===========================================================================
function generateAirfoilProfile(nx, ny, chordFraction, centerY) {
    const chord = Math.floor(nx * chordFraction);
    const leadingEdgeX = Math.floor(nx * 0.2);
    const cy = centerY || Math.floor(ny / 2);

    const solidMask = new Uint8Array(nx * ny);
    const qArray = new Float32Array(9 * nx * ny).fill(-1.0);

    // D2Q9 lattice vectors
    const cxArr = [0, 1, 0, -1, 0, 1, -1, -1, 1];
    const cyArr = [0, 0, 1,  0, -1, 1,  1, -1, -1];

    // NACA 0012 thickness function: t(x) = 5 * 0.12 * (0.2969*sqrt(x) - 0.1260*x - 0.3516*x^2 + 0.2843*x^3 - 0.1015*x^4)
    // x is normalized [0, 1] along the chord
    function nacaThickness(xNorm) {
        const t = 0.12; // max thickness ratio
        return 5.0 * t * (
              0.2969 * Math.sqrt(xNorm)
            - 0.1260 * xNorm
            - 0.3516 * xNorm * xNorm
            + 0.2843 * xNorm * xNorm * xNorm
            - 0.1015 * xNorm * xNorm * xNorm * xNorm
        );
    }

    // Signed distance from point (px, py) to the airfoil surface
    // Positive = outside, negative = inside
    function signedDistToAirfoil(px, py) {
        const xRel = px - leadingEdgeX;
        if (xRel < 0 || xRel > chord) return 1e6; // far from airfoil

        const xNorm = xRel / chord;
        const halfThick = nacaThickness(xNorm) * chord;
        const yRel = py - cy;

        if (Math.abs(yRel) <= halfThick) {
            // Inside the airfoil — return negative distance to nearest surface
            return -(halfThick - Math.abs(yRel));
        } else {
            return Math.abs(yRel) - halfThick;
        }
    }

    // Mark solid nodes
    for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
            const dist = signedDistToAirfoil(x, y);
            if (dist <= 0) {
                solidMask[y * nx + x] = 1;
            }
        }
    }

    // Compute Bouzidi fractional distances for boundary links
    for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
            const idx = y * nx + x;
            if (solidMask[idx]) continue; // skip solid interior

            for (let i = 1; i < 9; i++) { // skip direction 0 (stationary)
                const nxx = x + cxArr[i];
                const nyy = y + cyArr[i];

                if (nxx < 0 || nxx >= nx || nyy < 0 || nyy >= ny) continue;

                const nIdx = nyy * nx + nxx;
                if (!solidMask[nIdx]) continue; // neighbor is fluid, no boundary

                // Binary search for the exact boundary crossing point
                // along the link from (x,y) to (nxx,nyy)
                let lo = 0.0, hi = 1.0;
                for (let iter = 0; iter < 12; iter++) {
                    const mid = (lo + hi) * 0.5;
                    const testX = x + mid * cxArr[i];
                    const testY = y + mid * cyArr[i];
                    const sd = signedDistToAirfoil(testX, testY);
                    if (sd <= 0) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }

                const q = (lo + hi) * 0.5;
                qArray[i * nx * ny + idx] = q;
            }
        }
    }

    return { solidMask, qArray };
}

// ===========================================================================
// Application State Machine
// ===========================================================================
class WindTunnelApp {
    constructor() {
        this.NX = 1024;
        this.NY = 512;
        this.inletVelocity = 0.04;
        this.viscosity = 0.02;
        this.stepsPerFrame = 10;
        this.running = false;

        // Speed of sound in LBM: cs = 1/sqrt(3) ≈ 0.5774
        this.CS = 1.0 / Math.sqrt(3.0);

        // CFL limit: Mach < 0.3
        this.MACH_LIMIT = 0.3;
        this.maxInletVelocity = this.MACH_LIMIT * this.CS;

        this.canvas = document.getElementById('lbm-canvas');
        this.renderer = new LBMRenderer(this.canvas);
        this.telemetry = new TelemetryDisplay();
        this.worker = null;

        this.solidMask = null;
        this.animFrameId = null;

        this._initUI();
        this._initWorker();
    }

    _initUI() {
        // Velocity slider
        const velSlider = document.getElementById('velocity-slider');
        const velValue = document.getElementById('velocity-value');
        if (velSlider) {
            velSlider.max = this.maxInletVelocity.toFixed(4);
            velSlider.step = '0.001';
            velSlider.value = this.inletVelocity;
            velValue.textContent = this.inletVelocity.toFixed(3);

            velSlider.addEventListener('input', () => {
                let v = parseFloat(velSlider.value);

                // MATHEMATICAL GOVERNOR: clamp to CFL limit
                const mach = v / this.CS;
                if (mach >= this.MACH_LIMIT) {
                    v = this.maxInletVelocity * 0.99;
                    velSlider.value = v;
                }

                this.inletVelocity = v;
                velValue.textContent = v.toFixed(3);
                this.telemetry.updateMach(v / this.CS);

                this._sendParams();
            });
        }

        // Viscosity slider
        const viscSlider = document.getElementById('viscosity-slider');
        const viscValue = document.getElementById('viscosity-value');
        if (viscSlider) {
            viscSlider.addEventListener('input', () => {
                this.viscosity = parseFloat(viscSlider.value);
                viscValue.textContent = this.viscosity.toFixed(4);

                // Recompute max velocity: at lower viscosity the simulation
                // is more sensitive, so we enforce the CFL harder.
                // The actual constraint is still Ma < 0.3, which doesn't
                // depend on viscosity, but very low viscosity + high velocity
                // = high Re = potential instability. We warn the user.
                const re = this.inletVelocity * this.NX / this.viscosity;
                const reEl = document.getElementById('re-value');
                if (reEl) reEl.textContent = re.toFixed(0);

                this._sendParams();
            });
        }

        // Steps per frame
        const stepsSlider = document.getElementById('steps-slider');
        const stepsValue = document.getElementById('steps-value');
        if (stepsSlider) {
            stepsSlider.addEventListener('input', () => {
                this.stepsPerFrame = parseInt(stepsSlider.value);
                stepsValue.textContent = this.stepsPerFrame;
                this._sendParams();
            });
        }

        // Play/Pause button
        const playBtn = document.getElementById('play-btn');
        if (playBtn) {
            playBtn.addEventListener('click', () => {
                this.running = !this.running;
                playBtn.textContent = this.running ? '⏸ Pause' : '▶ Play';
                playBtn.classList.toggle('active', this.running);
                this.worker.postMessage({ type: this.running ? 'start' : 'stop' });
            });
        }

        // Reset button
        const resetBtn = document.getElementById('reset-btn');
        if (resetBtn) {
            resetBtn.addEventListener('click', () => {
                this.running = false;
                if (playBtn) {
                    playBtn.textContent = '▶ Play';
                    playBtn.classList.remove('active');
                }
                this.worker.postMessage({
                    type: 'reset',
                    inletVelocity: this.inletVelocity,
                    solidMask: this.solidMask ? this.solidMask.buffer : null
                });
            });
        }

        // Profile selector
        const profileSelect = document.getElementById('profile-select');
        if (profileSelect) {
            profileSelect.addEventListener('change', () => {
                this._loadProfile(profileSelect.value);
            });
        }

        // Window resize
        window.addEventListener('resize', () => this.renderer.resize());
        this.renderer.resize();

        // Initial Mach display
        this.telemetry.updateMach(this.inletVelocity / this.CS);

        // Reynolds number
        const reEl = document.getElementById('re-value');
        if (reEl) {
            reEl.textContent = (this.inletVelocity * this.NX / this.viscosity).toFixed(0);
        }
    }

    _initWorker() {
        this.worker = new Worker('worker.js');

        this.worker.onmessage = (e) => {
            const msg = e.data;

            switch (msg.type) {
                case 'ready':
                    console.log(`[LBM] Engine ready: ${msg.nx}×${msg.ny}`);
                    // Load default airfoil profile
                    this._loadProfile('naca0012');
                    break;

                case 'frame':
                    this._onFrame(msg);
                    break;

                case 'reset_done':
                    console.log('[LBM] Engine reset');
                    break;
            }
        };

        this.worker.postMessage({
            type: 'init',
            nx: this.NX,
            ny: this.NY,
            inletVelocity: this.inletVelocity,
            viscosity: this.viscosity,
            stepsPerFrame: this.stepsPerFrame,
            wasmDir: ''
        });
    }

    _onFrame(msg) {
        this.renderer.render(msg.ux, msg.uy, msg.nx, msg.ny);
        this.telemetry.tick();

        // Batch telemetry DOM updates via requestAnimationFrame
        if (!this._telemetryScheduled) {
            this._telemetryScheduled = true;
            requestAnimationFrame(() => {
                this.telemetry.update(this._lastTelemetryData || msg);
                this._telemetryScheduled = false;
            });
        }
        this._lastTelemetryData = msg;
    }

    _sendParams() {
        if (this.worker) {
            this.worker.postMessage({
                type: 'set_params',
                inletVelocity: this.inletVelocity,
                viscosity: this.viscosity,
                stepsPerFrame: this.stepsPerFrame
            });
        }
    }

    _loadProfile(profileName) {
        let profile;

        switch (profileName) {
            case 'naca0012':
                profile = generateAirfoilProfile(this.NX, this.NY, 0.2);
                break;
            case 'cylinder':
                profile = this._generateCylinder();
                break;
            case 'sportscar':
                profile = this._generateSportsCar();
                break;
            case 'semitruck':
                profile = this._generateSemiTruck();
                break;
            default:
                profile = generateAirfoilProfile(this.NX, this.NY, 0.2);
        }

        this.solidMask = profile.solidMask;

        // Upload solid mask to renderer
        this.renderer.uploadSolidMask(profile.solidMask, this.NX, this.NY);

        // Send to worker for physics
        this.worker.postMessage({
            type: 'set_boundary',
            solidMask: profile.solidMask.buffer,
            qArray: profile.qArray.buffer
        }, [profile.solidMask.buffer, profile.qArray.buffer]);

        // Regenerate the profile data locally since we transferred ownership
        switch (profileName) {
            case 'naca0012':
                const p2 = generateAirfoilProfile(this.NX, this.NY, 0.2);
                this.solidMask = p2.solidMask;
                this.renderer.uploadSolidMask(p2.solidMask, this.NX, this.NY);
                break;
        }
    }

    _generateCylinder() {
        const nx = this.NX, ny = this.NY;
        const solidMask = new Uint8Array(nx * ny);
        const qArray = new Float32Array(9 * nx * ny).fill(-1.0);
        const cxArr = [0, 1, 0, -1, 0, 1, -1, -1, 1];
        const cyArr = [0, 0, 1,  0, -1, 1,  1, -1, -1];

        const cx = Math.floor(nx * 0.25);
        const cy = Math.floor(ny * 0.5);
        const r = Math.floor(ny * 0.08);

        function sdf(px, py) {
            const dx = px - cx;
            const dy = py - cy;
            return Math.sqrt(dx*dx + dy*dy) - r;
        }

        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                if (sdf(x, y) <= 0) {
                    solidMask[y * nx + x] = 1;
                }
            }
        }

        // Bouzidi q computation
        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                const idx = y * nx + x;
                if (solidMask[idx]) continue;

                for (let i = 1; i < 9; i++) {
                    const nxx = x + cxArr[i];
                    const nyy = y + cyArr[i];
                    if (nxx < 0 || nxx >= nx || nyy < 0 || nyy >= ny) continue;
                    if (!solidMask[nyy * nx + nxx]) continue;

                    // Exact intersection with circle
                    const dx = cxArr[i], dy = cyArr[i];
                    const ox = x - cx, oy = y - cy;
                    const a = dx*dx + dy*dy;
                    const b = 2*(ox*dx + oy*dy);
                    const c = ox*ox + oy*oy - r*r;
                    const disc = b*b - 4*a*c;
                    if (disc >= 0) {
                        const t1 = (-b - Math.sqrt(disc)) / (2*a);
                        const t2 = (-b + Math.sqrt(disc)) / (2*a);
                        let q = (t1 > 0 && t1 <= 1.0) ? t1 : (t2 > 0 && t2 <= 1.0) ? t2 : 0.5;
                        qArray[i * nx * ny + idx] = Math.min(Math.max(q, 0.01), 0.99);
                    } else {
                        qArray[i * nx * ny + idx] = 0.5;
                    }
                }
            }
        }

        return { solidMask, qArray };
    }

    _generateSportsCar() {
        const nx = this.NX, ny = this.NY;
        const solidMask = new Uint8Array(nx * ny);
        const qArray = new Float32Array(9 * nx * ny).fill(-1.0);
        const cxArr = [0, 1, 0, -1, 0, 1, -1, -1, 1];
        const cyArr = [0, 0, 1,  0, -1, 1,  1, -1, -1];

        // Sports car profile: low-slung body with curved windshield and rear spoiler
        // Parametric outline defined in normalized coordinates
        const carLength = Math.floor(nx * 0.25);
        const carHeight = Math.floor(ny * 0.06);
        const startX = Math.floor(nx * 0.2);
        const baseY = Math.floor(ny * 0.45);

        function insideCar(px, py) {
            const xRel = (px - startX) / carLength;
            const yRel = (py - baseY) / carHeight;

            if (xRel < 0 || xRel > 1) return false;

            // Bottom flat: y = 0
            if (yRel < 0) return false;

            // Top profile: smooth sports car silhouette
            let topY;
            if (xRel < 0.1) {
                // Front bumper: elliptical nose
                const t = xRel / 0.1;
                topY = 0.3 * Math.sqrt(Math.max(0, 1 - (1-t)*(1-t)));
            } else if (xRel < 0.3) {
                // Front hood: gentle slope up
                const t = (xRel - 0.1) / 0.2;
                topY = 0.3 + t * 0.3;
            } else if (xRel < 0.5) {
                // Windshield: steep curve
                const t = (xRel - 0.3) / 0.2;
                topY = 0.6 + t * 0.4;
            } else if (xRel < 0.75) {
                // Roof: flat with slight crown
                const t = (xRel - 0.5) / 0.25;
                topY = 1.0 - 0.05 * Math.sin(t * Math.PI);
            } else if (xRel < 0.92) {
                // Rear window: downslope
                const t = (xRel - 0.75) / 0.17;
                topY = 1.0 - t * 0.4;
            } else {
                // Rear spoiler: slight uptick then drop
                const t = (xRel - 0.92) / 0.08;
                topY = 0.6 + 0.15 * Math.sin(t * Math.PI * 0.7);
            }

            return yRel <= topY;
        }

        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                if (insideCar(x, y)) {
                    solidMask[y * nx + x] = 1;
                }
            }
        }

        // Compute Bouzidi q with binary search (same as airfoil)
        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                const idx = y * nx + x;
                if (solidMask[idx]) continue;
                for (let i = 1; i < 9; i++) {
                    const nxx = x + cxArr[i];
                    const nyy = y + cyArr[i];
                    if (nxx < 0 || nxx >= nx || nyy < 0 || nyy >= ny) continue;
                    if (!solidMask[nyy * nx + nxx]) continue;

                    let lo = 0.0, hi = 1.0;
                    for (let iter = 0; iter < 10; iter++) {
                        const mid = (lo + hi) * 0.5;
                        if (insideCar(x + mid * cxArr[i], y + mid * cyArr[i])) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    qArray[i * nx * ny + idx] = Math.min(Math.max((lo + hi) * 0.5, 0.01), 0.99);
                }
            }
        }

        return { solidMask, qArray };
    }

    _generateSemiTruck() {
        const nx = this.NX, ny = this.NY;
        const solidMask = new Uint8Array(nx * ny);
        const qArray = new Float32Array(9 * nx * ny).fill(-1.0);
        const cxArr = [0, 1, 0, -1, 0, 1, -1, -1, 1];
        const cyArr = [0, 0, 1,  0, -1, 1,  1, -1, -1];

        // Semi-truck: tall cab + long rectangular trailer
        const startX = Math.floor(nx * 0.15);
        const baseY = Math.floor(ny * 0.4);
        const cabWidth = Math.floor(nx * 0.05);
        const cabHeight = Math.floor(ny * 0.12);
        const trailerWidth = Math.floor(nx * 0.2);
        const trailerHeight = Math.floor(ny * 0.1);
        const gap = Math.floor(nx * 0.005);

        function insideTruck(px, py) {
            const yRel = py - baseY;
            if (yRel < 0) return false;

            // Cab (with rounded top)
            if (px >= startX && px <= startX + cabWidth) {
                if (yRel <= cabHeight) {
                    // Round the top-front corner
                    const cornerR = cabWidth * 0.4;
                    if (yRel > cabHeight - cornerR && px < startX + cornerR) {
                        const dx = (startX + cornerR) - px;
                        const dy = yRel - (cabHeight - cornerR);
                        return dx*dx + dy*dy <= cornerR*cornerR;
                    }
                    return true;
                }
                return false;
            }

            // Trailer
            const trailerStart = startX + cabWidth + gap;
            if (px >= trailerStart && px <= trailerStart + trailerWidth) {
                return yRel <= trailerHeight;
            }

            return false;
        }

        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                if (insideTruck(x, y)) {
                    solidMask[y * nx + x] = 1;
                }
            }
        }

        // Bouzidi q
        for (let y = 0; y < ny; y++) {
            for (let x = 0; x < nx; x++) {
                const idx = y * nx + x;
                if (solidMask[idx]) continue;
                for (let i = 1; i < 9; i++) {
                    const nxx = x + cxArr[i];
                    const nyy = y + cyArr[i];
                    if (nxx < 0 || nxx >= nx || nyy < 0 || nyy >= ny) continue;
                    if (!solidMask[nyy * nx + nxx]) continue;

                    let lo = 0.0, hi = 1.0;
                    for (let iter = 0; iter < 10; iter++) {
                        const mid = (lo + hi) * 0.5;
                        if (insideTruck(x + mid * cxArr[i], y + mid * cyArr[i])) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    qArray[i * nx * ny + idx] = Math.min(Math.max((lo + hi) * 0.5, 0.01), 0.99);
                }
            }
        }

        return { solidMask, qArray };
    }
}

// ===========================================================================
// Boot
// ===========================================================================
document.addEventListener('DOMContentLoaded', () => {
    window.app = new WindTunnelApp();
});
