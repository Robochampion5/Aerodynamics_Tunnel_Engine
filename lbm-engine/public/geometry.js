// ===========================================================================
// geometry.js — Vehicle silhouettes → lattice solid mask + Bouzidi q-array
// ===========================================================================
// Shared by the page (SVG import via DOMParser), the physics worker
// (importScripts) and node tests (require).
//
// Data model
//   ring   = [[x, y], ...]            closed polygon (last point != first)
//   shape  = [ring, ...]              filled with the even-odd rule (holes)
//   shapes = [shape, ...]             union of shapes
// Built-in shapes are authored in a y-up frame. SVG input is y-down and is
// flipped on import.
//
// rasterize() samples the shapes at lattice nodes (integer x, y) and, for
// every fluid→solid lattice link, finds the exact fractional distance q to
// the first boundary crossing along the link by segment intersection.
// ===========================================================================

(function (root) {
'use strict';

const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];

// ---------------------------------------------------------------------------
// SVG path parsing (M L H V C S Q T A Z, absolute + relative)
// ---------------------------------------------------------------------------
const CURVE_SEGMENTS = 16;

function tokenizePath(d) {
    const re = /([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)/g;
    const out = [];
    let m;
    while ((m = re.exec(d)) !== null) out.push(m[1] ? m[1] : parseFloat(m[2]));
    return out;
}

function arcToPoints(x1, y1, rx, ry, phiDeg, largeArc, sweep, x2, y2, pts) {
    // SVG implementation notes F.6 (endpoint → center parameterization)
    if (rx === 0 || ry === 0) { pts.push([x2, y2]); return; }
    rx = Math.abs(rx); ry = Math.abs(ry);
    const phi = phiDeg * Math.PI / 180;
    const cp = Math.cos(phi), sp = Math.sin(phi);
    const dx = (x1 - x2) / 2, dy = (y1 - y2) / 2;
    const x1p = cp * dx + sp * dy, y1p = -sp * dx + cp * dy;
    const lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if (lam > 1) { rx *= Math.sqrt(lam); ry *= Math.sqrt(lam); }
    const num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p;
    const den = rx * rx * y1p * y1p + ry * ry * x1p * x1p;
    let co = Math.sqrt(Math.max(0, num / den));
    if (largeArc === sweep) co = -co;
    const cxp = co * rx * y1p / ry, cyp = -co * ry * x1p / rx;
    const cx = cp * cxp - sp * cyp + (x1 + x2) / 2;
    const cy = sp * cxp + cp * cyp + (y1 + y2) / 2;
    const ang = (ux, uy, vx, vy) => Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy);
    const t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry);
    let dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry);
    if (!sweep && dt > 0) dt -= 2 * Math.PI;
    if (sweep && dt < 0) dt += 2 * Math.PI;
    const n = Math.max(4, Math.ceil(Math.abs(dt) / (Math.PI / 16)));
    for (let k = 1; k <= n; k++) {
        const t = t1 + dt * k / n;
        const ex = rx * Math.cos(t), ey = ry * Math.sin(t);
        pts.push([cp * ex - sp * ey + cx, sp * ex + cp * ey + cy]);
    }
}

// Returns a list of rings (subpaths) in path coordinates
function parsePath(d) {
    const tk = tokenizePath(d);
    const rings = [];
    let ring = null;
    let i = 0, cmd = null;
    let x = 0, y = 0, sx = 0, sy = 0;
    let lcx = 0, lcy = 0, lastCmd = '';

    const num = () => {
        const v = tk[i++];
        if (typeof v !== 'number') throw new Error('Malformed SVG path near token ' + (i - 1));
        return v;
    };
    const startRing = () => {
        if (ring && ring.length > 2) rings.push(ring);
        ring = [[x, y]];
    };
    const lineTo = (nx, ny) => { if (!ring) startRing(); ring.push([nx, ny]); x = nx; y = ny; };

    while (i < tk.length) {
        if (typeof tk[i] === 'string') cmd = tk[i++];
        else if (cmd === null) throw new Error('SVG path must start with a command');
        const rel = cmd === cmd.toLowerCase();
        const C = cmd.toUpperCase();
        const ox = rel ? x : 0, oy = rel ? y : 0;

        switch (C) {
            case 'M': {
                x = num() + ox; y = num() + oy; sx = x; sy = y;
                startRing();
                cmd = rel ? 'l' : 'L';   // implicit lineto for following pairs
                break;
            }
            case 'L': lineTo(num() + ox, num() + oy); break;
            case 'H': lineTo(num() + (rel ? x : 0), y); break;
            case 'V': lineTo(x, num() + (rel ? y : 0)); break;
            case 'C': case 'S': case 'Q': case 'T': {
                let c1x, c1y, c2x = 0, c2y = 0;
                const reflect = (/[CS]/.test(lastCmd) && /[CS]/.test(C)) || (/[QT]/.test(lastCmd) && /[QT]/.test(C));
                if (C === 'C') { c1x = num() + ox; c1y = num() + oy; c2x = num() + ox; c2y = num() + oy; }
                else if (C === 'S') { c1x = reflect ? 2 * x - lcx : x; c1y = reflect ? 2 * y - lcy : y; c2x = num() + ox; c2y = num() + oy; }
                else if (C === 'Q') { c1x = num() + ox; c1y = num() + oy; }
                else { c1x = reflect ? 2 * x - lcx : x; c1y = reflect ? 2 * y - lcy : y; }
                const ex = num() + ox, ey = num() + oy;
                if (!ring) startRing();
                const x0 = x, y0 = y;
                for (let k = 1; k <= CURVE_SEGMENTS; k++) {
                    const t = k / CURVE_SEGMENTS, u = 1 - t;
                    if (C === 'C' || C === 'S') {
                        ring.push([u*u*u*x0 + 3*u*u*t*c1x + 3*u*t*t*c2x + t*t*t*ex,
                                   u*u*u*y0 + 3*u*u*t*c1y + 3*u*t*t*c2y + t*t*t*ey]);
                    } else {
                        ring.push([u*u*x0 + 2*u*t*c1x + t*t*ex, u*u*y0 + 2*u*t*c1y + t*t*ey]);
                    }
                }
                if (C === 'C' || C === 'S') { lcx = c2x; lcy = c2y; } else { lcx = c1x; lcy = c1y; }
                x = ex; y = ey;
                break;
            }
            case 'A': {
                const rx = num(), ry = num(), rot = num(), la = num(), sw = num();
                const ex = num() + ox, ey = num() + oy;
                if (!ring) startRing();
                arcToPoints(x, y, rx, ry, rot, !!la, !!sw, ex, ey, ring);
                x = ex; y = ey;
                break;
            }
            case 'Z': {
                if (ring && ring.length > 2) rings.push(ring);
                ring = null;
                x = sx; y = sy;
                break;
            }
            default:
                throw new Error('Unsupported SVG path command: ' + cmd);
        }
        lastCmd = C;
    }
    if (ring && ring.length > 2) rings.push(ring);
    return rings.map(dedupe).filter(r => r.length > 2);
}

function dedupe(ring) {
    const out = [];
    for (const p of ring) {
        const q = out[out.length - 1];
        if (!q || Math.abs(q[0] - p[0]) > 1e-9 || Math.abs(q[1] - p[1]) > 1e-9) out.push(p);
    }
    if (out.length > 1) {
        const a = out[0], b = out[out.length - 1];
        if (Math.abs(a[0] - b[0]) < 1e-9 && Math.abs(a[1] - b[1]) < 1e-9) out.pop();
    }
    return out;
}

// ---------------------------------------------------------------------------
// SVG documents → shapes (y-up). Uses DOMParser when present (page) and a
// regex fallback elsewhere (no nested group transforms in the fallback).
// ---------------------------------------------------------------------------
function matMul(a, b) {   // 2x3 affine [a b c d e f]
    return [a[0]*b[0] + a[2]*b[1], a[1]*b[0] + a[3]*b[1],
            a[0]*b[2] + a[2]*b[3], a[1]*b[2] + a[3]*b[3],
            a[0]*b[4] + a[2]*b[5] + a[4], a[1]*b[4] + a[3]*b[5] + a[5]];
}
const IDENT = [1, 0, 0, 1, 0, 0];

function parseTransform(str) {
    let m = IDENT.slice();
    if (!str) return m;
    const re = /(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)/g;
    let t;
    while ((t = re.exec(str)) !== null) {
        const v = t[2].split(/[\s,]+/).filter(Boolean).map(Number);
        let k = IDENT;
        switch (t[1]) {
            case 'matrix': k = v.slice(0, 6); break;
            case 'translate': k = [1, 0, 0, 1, v[0] || 0, v[1] || 0]; break;
            case 'scale': k = [v[0], 0, 0, v.length > 1 ? v[1] : v[0], 0, 0]; break;
            case 'rotate': {
                const a = (v[0] || 0) * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
                k = [c, s, -s, c, 0, 0];
                if (v.length > 2) k = matMul(matMul([1, 0, 0, 1, v[1], v[2]], k), [1, 0, 0, 1, -v[1], -v[2]]);
                break;
            }
            case 'skewX': k = [1, 0, Math.tan(v[0] * Math.PI / 180), 1, 0, 0]; break;
            case 'skewY': k = [1, Math.tan(v[0] * Math.PI / 180), 0, 1, 0, 0]; break;
        }
        m = matMul(m, k);
    }
    return m;
}

function applyMat(rings, m) {
    return rings.map(r => r.map(([x, y]) => [m[0]*x + m[2]*y + m[4], m[1]*x + m[3]*y + m[5]]));
}

function ellipseRing(cx, cy, rx, ry, n) {
    const r = [];
    n = n || 128;
    for (let k = 0; k < n; k++) {
        const t = 2 * Math.PI * k / n;
        r.push([cx + rx * Math.cos(t), cy + ry * Math.sin(t)]);
    }
    return r;
}

function pointsAttr(s) {
    const v = (s || '').split(/[\s,]+/).filter(Boolean).map(Number);
    const r = [];
    for (let k = 0; k + 1 < v.length; k += 2) r.push([v[k], v[k + 1]]);
    return r;
}

function elementToRings(tag, get) {
    const n = (a) => parseFloat(get(a) || '0');
    switch (tag) {
        case 'path': return get('d') ? parsePath(get('d')) : [];
        case 'polygon': case 'polyline': { const r = pointsAttr(get('points')); return r.length > 2 ? [r] : []; }
        case 'rect': {
            const x = n('x'), y = n('y'), w = n('width'), h = n('height');
            return w > 0 && h > 0 ? [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]] : [];
        }
        case 'circle': return n('r') > 0 ? [ellipseRing(n('cx'), n('cy'), n('r'), n('r'))] : [];
        case 'ellipse': return n('rx') > 0 && n('ry') > 0 ? [ellipseRing(n('cx'), n('cy'), n('rx'), n('ry'))] : [];
        default: return [];
    }
}

const SHAPE_TAGS = ['path', 'polygon', 'polyline', 'rect', 'circle', 'ellipse'];
const SKIP_TAGS = ['defs', 'clippath', 'mask', 'symbol', 'style', 'title', 'metadata', 'pattern', 'marker'];

function parseSvgDocument(text) {
    const shapes = [];
    if (typeof DOMParser !== 'undefined') {
        const doc = new DOMParser().parseFromString(text, 'image/svg+xml');
        if (doc.getElementsByTagName('parsererror').length) throw new Error('Not a valid SVG file');
        const walk = (el, m) => {
            const tag = (el.localName || '').toLowerCase();
            if (SKIP_TAGS.includes(tag)) return;
            if (el.getAttribute('display') === 'none') return;
            const mm = matMul(m, parseTransform(el.getAttribute('transform')));
            if (SHAPE_TAGS.includes(tag)) {
                const rings = elementToRings(tag, (a) => el.getAttribute(a));
                if (rings.length) shapes.push(applyMat(rings, mm));
            }
            for (const c of Array.from(el.children || [])) walk(c, mm);
        };
        walk(doc.documentElement, IDENT);
    } else {
        const re = /<(path|polygon|polyline|rect|circle|ellipse)\b([^>]*)>/gi;
        let m;
        while ((m = re.exec(text)) !== null) {
            const attrs = {};
            const ar = /([a-zA-Z_:-]+)\s*=\s*("([^"]*)"|'([^']*)')/g;
            let a;
            while ((a = ar.exec(m[2])) !== null) attrs[a[1]] = a[3] !== undefined ? a[3] : a[4];
            const rings = elementToRings(m[1].toLowerCase(), (k) => attrs[k]);
            if (rings.length) shapes.push(applyMat(rings, parseTransform(attrs.transform)));
        }
    }
    if (!shapes.length) throw new Error('No filled shapes (path, polygon, rect, circle, ellipse) found in the SVG');
    // SVG is y-down: flip to the y-up lattice frame
    return shapes.map(s => s.map(r => r.map(([x, y]) => [x, -y])));
}

// ---------------------------------------------------------------------------
// Built-in profiles (y-up, arbitrary units; placement normalizes them)
// ---------------------------------------------------------------------------
function nacaRing(code, n) {
    // NACA 4-digit (m p tt), cosine spacing, closed trailing edge
    const m = parseInt(code[0], 10) / 100, p = parseInt(code[1], 10) / 10, t = parseInt(code.slice(2), 10) / 100;
    n = n || 160;
    const upper = [], lower = [];
    for (let k = 0; k <= n; k++) {
        const x = 0.5 * (1 - Math.cos(Math.PI * k / n));
        const yt = 5 * t * (0.2969 * Math.sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
        let yc = 0, dy = 0;
        if (m > 0) {
            if (x < p) { yc = m / (p * p) * (2 * p * x - x * x); dy = 2 * m / (p * p) * (p - x); }
            else { yc = m / ((1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x - x * x); dy = 2 * m / ((1 - p) ** 2) * (p - x); }
        }
        const th = Math.atan(dy);
        upper.push([x - yt * Math.sin(th), yc + yt * Math.cos(th)]);
        lower.push([x + yt * Math.sin(th), yc - yt * Math.cos(th)]);
    }
    // TE → upper surface → LE → lower surface → TE
    return dedupe(upper.reverse().concat(lower.slice(1)));
}

function spline(points, samplesPerSpan) {
    // Closed Catmull-Rom spline through control points → smooth ring
    const out = [], n = points.length, s = samplesPerSpan || 10;
    for (let i = 0; i < n; i++) {
        const p0 = points[(i - 1 + n) % n], p1 = points[i], p2 = points[(i + 1) % n], p3 = points[(i + 2) % n];
        for (let k = 0; k < s; k++) {
            const t = k / s, t2 = t * t, t3 = t2 * t;
            out.push([0, 1].map(d => 0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t +
                (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)));
        }
    }
    return out;
}

const PROFILES = {
    sportscar: {
        label: 'Sports car', kind: 'vehicle', length: 0.3, cx: 0.3, ground: true,
        shapes: () => {
            // Low wedge-nosed coupe: body + two wheels (union)
            const body = spline([
                [0.000, 0.105], [0.012, 0.150], [0.060, 0.172], [0.180, 0.196], [0.300, 0.214],
                [0.380, 0.236], [0.470, 0.290], [0.560, 0.312], [0.650, 0.305], [0.760, 0.268],
                [0.880, 0.238], [0.955, 0.250], [0.985, 0.258], [1.000, 0.215], [0.992, 0.130],
                [0.940, 0.072], [0.840, 0.062], [0.200, 0.062], [0.050, 0.068], [0.010, 0.085]
            ], 12);
            return [[body], [ellipseRing(0.185, 0.072, 0.072, 0.072, 96)], [ellipseRing(0.800, 0.072, 0.072, 0.072, 96)]];
        }
    },
    semitruck: {
        label: 'Semi-truck', kind: 'vehicle', length: 0.46, cx: 0.34, ground: true,
        shapes: () => {
            const cab = spline([
                [0.000, 0.080], [0.000, 0.230], [0.012, 0.300], [0.040, 0.335], [0.090, 0.360],
                [0.160, 0.365], [0.175, 0.340], [0.175, 0.080], [0.120, 0.060], [0.040, 0.060]
            ], 8);
            const fairing = [[0.100, 0.355], [0.185, 0.430], [0.185, 0.340], [0.150, 0.340]];
            const trailer = [[0.195, 0.080], [0.195, 0.430], [1.000, 0.430], [1.000, 0.080]];
            return [[cab], [fairing], [trailer],
                [ellipseRing(0.090, 0.050, 0.050, 0.050, 64)], [ellipseRing(0.260, 0.050, 0.050, 0.050, 64)],
                [ellipseRing(0.850, 0.050, 0.050, 0.050, 64)], [ellipseRing(0.950, 0.050, 0.050, 0.050, 64)]];
        }
    },
    naca0012: {
        label: 'NACA 0012 airfoil', kind: 'airfoil', length: 0.22, cx: 0.3, cy: 0.5,
        shapes: () => [[nacaRing('0012')]]
    },
    naca4412: {
        label: 'NACA 4412 airfoil', kind: 'airfoil', length: 0.22, cx: 0.3, cy: 0.5,
        shapes: () => [[nacaRing('4412')]]
    },
    cylinder: {
        label: 'Cylinder (Von Kármán)', kind: 'bluff', length: 0.075, cx: 0.22, cy: 0.5,
        shapes: () => [[ellipseRing(0, 0, 1, 1, 256)]]
    },
    plate: {
        label: 'Flat plate', kind: 'bluff', length: 0.012, cx: 0.25, cy: 0.5,
        shapes: () => [[[[0, -6], [1, -6], [1, 6], [0, 6]]]]
    }
};

// ---------------------------------------------------------------------------
// Placement: normalize, rotate (angle of attack), scale and position on the
// lattice. opts: { nx, ny, length (fraction of nx), cx, cy (fractions),
//                  aoaDeg, ground (rest on the floor), groundGap (cells) }
// ---------------------------------------------------------------------------
function bboxOf(shapes) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const s of shapes) for (const r of s) for (const [x, y] of r) {
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
}

function placeShapes(shapes, opts) {
    const nx = opts.nx, ny = opts.ny;
    const b0 = bboxOf(shapes);
    if (!(b0.w > 0) || !(b0.h > 0)) throw new Error('Shape has zero size');
    const pcx = (b0.x0 + b0.x1) / 2, pcy = (b0.y0 + b0.y1) / 2;

    // Streamwise extent = length * nx, but never taller than 60% of the tunnel
    let scale = (opts.length * nx) / b0.w;
    scale = Math.min(scale, (0.6 * ny) / b0.h);

    // Nose-up angle of attack = clockwise rotation in the y-up frame
    const a = -(opts.aoaDeg || 0) * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
    let placed = shapes.map(s => s.map(r => r.map(([x, y]) => {
        const lx = (x - pcx) * scale, ly = (y - pcy) * scale;
        return [ca * lx - sa * ly, sa * lx + ca * ly];
    })));

    const b1 = bboxOf(placed);
    const tx = opts.cx * nx - (b1.x0 + b1.x1) / 2;
    const ty = opts.ground ? (opts.groundGap || 2) - b1.y0 : (opts.cy * ny) - (b1.y0 + b1.y1) / 2;
    placed = placed.map(s => s.map(r => r.map(([x, y]) => [x + tx, y + ty])));
    return { shapes: placed, chord: b0.w * scale, bbox: bboxOf(placed) };
}

// ---------------------------------------------------------------------------
// Rasterization: union of even-odd shapes → solidMask (Uint8Array nx*ny)
// plus Bouzidi qArray (Float32Array 9*nx*ny, -1 where not a wall link)
// ---------------------------------------------------------------------------
function rasterize(shapes, nx, ny) {
    const N = nx * ny;
    const solid = new Uint8Array(N);

    const edges = [];
    for (const s of shapes) for (const r of s) {
        for (let k = 0; k < r.length; k++) {
            const a = r[k], b = r[(k + 1) % r.length];
            if (a[0] !== b[0] || a[1] !== b[1]) edges.push([a[0], a[1], b[0], b[1]]);
        }
    }

    // Scanline even-odd fill per shape, OR-ed into the mask (shape union)
    const xs = [];
    for (const s of shapes) {
        const bb = bboxOf([s]);
        const yA = Math.max(0, Math.ceil(bb.y0)), yB = Math.min(ny - 1, Math.floor(bb.y1));
        for (let y = yA; y <= yB; y++) {
            xs.length = 0;
            for (const r of s) {
                for (let k = 0; k < r.length; k++) {
                    const [x0, y0] = r[k], [x1, y1] = r[(k + 1) % r.length];
                    if ((y0 <= y && y1 > y) || (y1 <= y && y0 > y)) xs.push(x0 + (y - y0) * (x1 - x0) / (y1 - y0));
                }
            }
            xs.sort((p, q) => p - q);
            for (let k = 0; k + 1 < xs.length; k += 2) {
                const xa = Math.max(0, Math.ceil(xs[k])), xb = Math.min(nx - 1, Math.floor(xs[k + 1]));
                for (let x = xa; x <= xb; x++) solid[y * nx + x] = 1;
            }
        }
    }

    // Bucket edges on a coarse grid to accelerate link/edge intersection
    const G = 8, gw = Math.ceil(nx / G) + 1, gh = Math.ceil(ny / G) + 1;
    const buckets = new Map();
    edges.forEach((e, id) => {
        const gx0 = Math.max(0, Math.floor((Math.min(e[0], e[2]) - 1) / G)), gx1 = Math.min(gw - 1, Math.floor((Math.max(e[0], e[2]) + 1) / G));
        const gy0 = Math.max(0, Math.floor((Math.min(e[1], e[3]) - 1) / G)), gy1 = Math.min(gh - 1, Math.floor((Math.max(e[1], e[3]) + 1) / G));
        for (let gy = gy0; gy <= gy1; gy++) for (let gx = gx0; gx <= gx1; gx++) {
            const key = gy * gw + gx;
            let b = buckets.get(key);
            if (!b) { b = []; buckets.set(key, b); }
            b.push(id);
        }
    });

    const qArray = new Float32Array(9 * N).fill(-1);
    let links = 0, fallback = 0;
    for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
            const idx = y * nx + x;
            if (solid[idx]) continue;
            for (let i = 1; i < 9; i++) {
                const xn = x + CX[i], yn = y + CY[i];
                if (xn < 0 || xn >= nx || yn < 0 || yn >= ny || !solid[yn * nx + xn]) continue;
                // Nearest crossing of the link (x,y)→(xn,yn) with any edge
                let best = Infinity;
                const kA = Math.floor(y / G) * gw + Math.floor(x / G);
                const kB = Math.floor(yn / G) * gw + Math.floor(xn / G);
                for (const key of kA === kB ? [kA] : [kA, kB]) {
                    const b = buckets.get(key);
                    if (!b) continue;
                    for (const id of b) {
                        const e = edges[id];
                        const ex = e[2] - e[0], ey = e[3] - e[1];
                        const den = CX[i] * ey - CY[i] * ex;
                        if (Math.abs(den) < 1e-12) continue;
                        const wx = e[0] - x, wy = e[1] - y;
                        const t = (wx * ey - wy * ex) / den;      // along the link
                        const u = (wx * CY[i] - wy * CX[i]) / den; // along the edge
                        if (t >= 0 && t <= 1 + 1e-9 && u >= -1e-9 && u <= 1 + 1e-9 && t < best) best = t;
                    }
                }
                let q;
                if (best === Infinity) { q = 0.5; fallback++; }
                else q = Math.min(1, Math.max(1e-3, best));
                qArray[i * N + idx] = q;
                links++;
            }
        }
    }

    let solidCount = 0, yMin = ny, yMax = -1;
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
        if (solid[y * nx + x]) { solidCount++; if (y < yMin) yMin = y; if (y > yMax) yMax = y; }
    }
    return { solidMask: solid, qArray, links, fallback, solidCount, frontalCells: yMax >= yMin ? yMax - yMin + 1 : 0 };
}

// Build everything for a built-in profile key or custom (imported) shapes.
// spec: { profile, custom, size (multiplier), aoa (deg), ground (bool|undefined) }
function buildBody(spec, nx, ny) {
    const prof = spec.custom ? null : PROFILES[spec.profile];
    if (!spec.custom && !prof) throw new Error('Unknown profile ' + spec.profile);
    const shapes = spec.custom ? spec.custom : prof.shapes();
    const base = prof || { kind: 'vehicle', length: 0.3, cx: 0.3, cy: 0.5, ground: true };
    const placed = placeShapes(shapes, {
        nx, ny,
        length: (spec.size || 1) * base.length,
        cx: base.cx, cy: base.cy !== undefined ? base.cy : 0.5,
        aoaDeg: spec.aoa || 0,
        ground: spec.ground !== undefined && spec.ground !== null ? spec.ground : !!base.ground,
        groundGap: spec.groundGap || 2
    });
    const r = rasterize(placed.shapes, nx, ny);
    if (r.solidCount === 0) throw new Error('Body is smaller than one lattice cell');
    // Reference length: chord for airfoils, frontal height otherwise
    const refLength = base.kind === 'airfoil' ? placed.chord : Math.max(1, r.frontalCells);
    return Object.assign(r, { refLength, kind: base.kind });
}

const API = { PROFILES, parsePath, parseSvgDocument, placeShapes, rasterize, buildBody, nacaRing, bboxOf };
if (typeof module !== 'undefined' && module.exports) module.exports = API;
root.LBMGeometry = API;

})(typeof self !== 'undefined' ? self : globalThis);
