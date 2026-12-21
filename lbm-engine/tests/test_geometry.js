// ===========================================================================
// test_geometry.js — node tests for public/geometry.js
//   node tests/test_geometry.js
// ===========================================================================
'use strict';
const path = require('path');
const G = require(path.join(__dirname, '..', 'public', 'geometry.js'));

let fail = 0;
function check(cond, msg) {
    console.log((cond ? '  PASS  ' : '  FAIL  ') + msg);
    if (!cond) fail++;
}

const NX = 1024, NY = 512, N = NX * NY;
const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];

console.log('[1] SVG path parser');
{
    const rings = G.parsePath('M10 10 h 20 v 20 H 10 Z M 15 15 l 5 0 l 0 5 z');
    check(rings.length === 2 && rings[0].length === 4 && rings[1].length === 3, `two subpaths with 4 and 3 vertices (got ${rings.map(r => r.length)})`);
    const curve = G.parsePath('M0 0 C 0 10 10 10 10 0 S 20 -10 20 0 Q 25 5 30 0 T 40 0 A 5 5 0 0 1 50 0 Z');
    const last = curve[0][curve[0].length - 1];
    check(Math.abs(last[0] - 50) < 1e-6 && Math.abs(last[1]) < 1e-6, `C/S/Q/T/A commands end at (50, 0) (got ${last.map(v => v.toFixed(3))})`);
    let threw = false;
    try { G.parsePath('10 10 L 5 5'); } catch (e) { threw = true; }
    check(threw, 'path without leading command is rejected');
}

console.log('[2] SVG document import (regex fallback; no DOMParser in node)');
{
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40">
        <rect x="0" y="10" width="100" height="20"/>
        <circle cx="20" cy="35" r="5"/><ellipse cx="80" cy="35" rx="5" ry="5"/>
        <polygon points="40,10 60,0 60,10"/></svg>`;
    const shapes = G.parseSvgDocument(svg);
    check(shapes.length === 4, `4 shapes imported (got ${shapes.length})`);
    const bb = G.bboxOf(shapes);
    check(bb.y1 <= 0 && bb.y0 >= -40, 'SVG y-down flipped to y-up');
    const body = G.buildBody({ custom: shapes }, NX, NY);
    check(body.solidCount > 1000 && body.fallback === 0, `imported body rasterized (${body.solidCount} solid cells, ${body.links} links)`);
}

console.log('[3] Cylinder rasterization and exact Bouzidi q');
{
    const R = 30.3, cx = 300.2, cy = 255.7;
    const ring = [];
    for (let k = 0; k < 2048; k++) ring.push([cx + R * Math.cos(2 * Math.PI * k / 2048), cy + R * Math.sin(2 * Math.PI * k / 2048)]);
    const r = G.rasterize([[ring]], NX, NY);
    let maskErr = 0, qErr = 0, linkCount = 0, linkErr = 0;
    for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) {
        const inside = Math.hypot(x - cx, y - cy) < R;
        const s = r.solidMask[y * NX + x];
        if (Math.abs(Math.hypot(x - cx, y - cy) - R) > 0.05 && inside !== !!s) maskErr++;
        if (s) continue;
        for (let i = 1; i < 9; i++) {
            const q = r.qArray[i * N + y * NX + x];
            const xn = x + CX[i], yn = y + CY[i];
            const isLink = !!r.solidMask[yn * NX + xn];
            if (isLink !== (q >= 0)) linkErr++;
            if (!isLink) continue;
            linkCount++;
            // analytic: |p + t c - c0| = R
            const ox = x - cx, oy = y - cy, a = CX[i] ** 2 + CY[i] ** 2, b = 2 * (ox * CX[i] + oy * CY[i]), c = ox * ox + oy * oy - R * R;
            const t = (-b - Math.sqrt(b * b - 4 * a * c)) / (2 * a);
            qErr = Math.max(qErr, Math.abs(t - q));
        }
    }
    check(maskErr === 0, `solid mask matches analytic disc (${maskErr} mismatches)`);
    check(linkErr === 0, `q >= 0 exactly on fluid→solid links (${linkCount} links, ${linkErr} errors)`);
    check(qErr < 2e-3, `max |q - q_exact| = ${qErr.toExponential(2)} (polygonal circle, 2048 sides)`);
}

console.log('[4] Built-in profiles');
for (const key of Object.keys(G.PROFILES)) {
    const t0 = Date.now();
    const b = G.buildBody({ profile: key }, NX, NY);
    const ms = Date.now() - t0;
    let groundOk = true;
    if (G.PROFILES[key].ground) {
        let minY = NY;
        for (let i = 0; i < N; i++) if (b.solidMask[i]) minY = Math.min(minY, Math.floor(i / NX));
        groundOk = minY >= 1 && minY <= 4;
    }
    check(b.solidCount > 200 && b.fallback === 0 && groundOk && b.refLength > 10,
        `${key.padEnd(10)} solid=${b.solidCount} links=${b.links} ref=${b.refLength.toFixed(1)} (${ms} ms)`);
}

console.log('[5] Angle of attack rotates nose-up');
{
    const leY = (aoa) => {
        const p = G.placeShapes([[G.nacaRing('0012')]], { nx: NX, ny: NY, length: 0.22, cx: 0.3, cy: 0.5, aoaDeg: aoa });
        let best = null;
        for (const [x, y] of p.shapes[0][0]) if (!best || x < best[0]) best = [x, y];
        return best[1];
    };
    check(leY(10) > leY(0) + 5, `leading edge rises at +10° (Δy = ${(leY(10) - leY(0)).toFixed(1)} cells)`);
}

console.log(fail ? `\nFAILED (${fail})` : '\nALL GEOMETRY TESTS PASSED');
process.exit(fail ? 1 : 0);
