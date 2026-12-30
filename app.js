// NeuroAtlas viewer v0. No dependencies. WebGL2 points and lines over viewer/data/atlas.json.
// Rule kept here as in the build: nothing is drawn that is not in the data file.

const $ = (id) => document.getElementById(id);
const FLAG_RGB = { MEASURED: [0.72, 0.86, 1.0], PREDICTED: [1.0, 0.7, 0.28], MODELED: [0.74, 0.62, 1.0], GAP: [1.0, 0.33, 0.4] };
const FLAG_TEXT = {
  MEASURED: 'Measured: recorded from tissue or an animal.',
  PREDICTED: 'Predicted: output of a model or detector.',
  MODELED: 'Modeled: an average, atlas or curated convention.',
  GAP: 'Gap: no measurement exists, or the source says it is unknown.',
};
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
const fmtN = (n) => Number(n).toLocaleString('en-US');
// Data loading. In the single-file build each payload sits in the page as gzip plus base64.
function EMB(name) { return document.getElementById('na-' + name); }
async function loadBytes(name, url) {
  const el = EMB(name);
  if (!el) { const r = await fetch(url); if (!r.ok) throw new Error('missing ' + url); return new Uint8Array(await r.arrayBuffer()); }
  const bin = atob(el.textContent.replace(/\s+/g, '')), raw = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i);
  return new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}
async function loadJSON(name, url) { return JSON.parse(new TextDecoder().decode(await loadBytes(name, url))); }
function fmtExtent(ext, unit) {
  if (!ext) return 'no spatial extent ingested';
  if (unit === 'angstrom') return ext.map((v) => Math.round(v)).join(' × ') + ' Å';
  const big = Math.max(...ext);
  if (big >= 1000) return ext.map((v) => (v / 1000).toFixed(v / 1000 >= 10 ? 0 : 1)).join(' × ') + ' mm';
  return ext.map((v) => Math.round(v)).join(' × ') + ' µm';
}
function fmtVal(v) {
  if (v == null) return 'none';
  if (typeof v === 'number') return Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(3) : String(+v.toPrecision(6));
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

// ------------------------------------------------------------------ math
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
  o[0] = f / aspect; o[5] = f; o[10] = (far + near) / (near - far); o[11] = -1; o[14] = (2 * far * near) / (near - far);
  return o;
}
function lookAt(e, t, up) {
  let zx = e[0] - t[0], zy = e[1] - t[1], zz = e[2] - t[2];
  let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const o = new Float32Array(16);
  o[0] = xx; o[1] = yx; o[2] = zx; o[4] = xy; o[5] = yy; o[6] = zy; o[8] = xz; o[9] = yz; o[10] = zz;
  o[12] = -(xx * e[0] + xy * e[1] + xz * e[2]); o[13] = -(yx * e[0] + yy * e[1] + yz * e[2]); o[14] = -(zx * e[0] + zy * e[1] + zz * e[2]); o[15] = 1;
  return o;
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}

// ------------------------------------------------------------------ GL
const canvas = $('gl');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
function fatal(msg) { const f = $('fatal'); f.hidden = false; f.textContent = msg; throw new Error(msg); }
if (!gl) fatal('This viewer needs WebGL2, which this browser did not provide.');

function program(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) fatal('Shader error: ' + gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) fatal('Link error: ' + gl.getProgramInfoLog(p));
  return p;
}
const PT = program(`#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aCol; layout(location=2) in float aVal; layout(location=3) in float aSize;
uniform mat4 uVP; uniform float uPx; uniform float uAlpha; uniform float uMinPx; uniform float uFocus; uniform float uCues; uniform float uScale; uniform float uIn;
out vec3 vCol; out float vA; out float vBlur;
void main(){ vec4 p = uVP * vec4(aPos, 1.0); gl_Position = p;
  float s = aSize * uPx / max(p.w, 0.0001);
  // Depth cues, a display choice (see the Layers panel). rel is distance from the focus plane, in focus distances.
  // uScale is the radius of the brain in view (uIn = 1), or the focus distance when no single brain is in view (uIn = 0).
  float rel = (p.w - uFocus) / max(uScale, 0.0001);
  float haze = uCues * smoothstep(mix(0.35, -0.1, uIn), mix(3.0, 1.3, uIn), rel);                 // far points only
  float blur = uCues * clamp(abs(rel) * mix(0.5, 0.75, uIn) - mix(0.35, 0.4, uIn), 0.0, 0.9);     // both sides of the focus
  float grow = 1.0 + blur;
  gl_PointSize = clamp(s * grow, uMinPx, 56.0);
  vec3 grey = vec3(dot(aCol, vec3(0.299, 0.587, 0.114)));
  vCol = mix(aCol, grey, 0.35 * haze);                           // hue stays readable: at most 35 percent
  vBlur = clamp(blur, 0.0, 1.0);
  vA = uAlpha * aVal * clamp(s / uMinPx, 0.5, 1.0) * (1.0 - 0.5 * haze) / grow; }`,
`#version 300 es
precision mediump float; in vec3 vCol; in float vA; in float vBlur; uniform int uKind; out vec4 o;
void main(){ vec2 c = gl_PointCoord * 2.0 - 1.0; float r = length(c); if (r > 1.0) discard;
  float a = uKind == 1 ? smoothstep(0.14, 0.0, abs(r - 0.76)) + 0.10 * (1.0 - r)
                       : mix(exp(-r * r * 5.0) * 0.75 + 0.9 * smoothstep(0.38, 0.0, r), exp(-r * r * 2.2) * 1.1, vBlur);
  o = vec4(vCol * a * vA, 1.0); }`);
const LN = program(`#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in float aA; uniform mat4 uVP; out float vA;
void main(){ gl_Position = uVP * vec4(aPos, 1.0); vA = aA; }`,
`#version 300 es
precision mediump float; in float vA; uniform vec3 uCol; uniform float uAlpha; out vec4 o;
void main(){ o = vec4(uCol * vA * uAlpha, 1.0); }`);
const U = (p, n) => gl.getUniformLocation(p, n);
const uPT = { vp: U(PT, 'uVP'), px: U(PT, 'uPx'), alpha: U(PT, 'uAlpha'), kind: U(PT, 'uKind'), minPx: U(PT, 'uMinPx'), focus: U(PT, 'uFocus'), cues: U(PT, 'uCues'), scale: U(PT, 'uScale'), inSys: U(PT, 'uIn') };
const uLN = { vp: U(LN, 'uVP'), col: U(LN, 'uCol'), alpha: U(LN, 'uAlpha') };

function buf(data, usage) { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage || gl.STATIC_DRAW); return b; }

// ------------------------------------------------------------------ state
let A = null;               // atlas
const SYS = new Map();      // id -> system
const LAYERS = [];          // point layers with GPU state
const LINES = [];
let boxLines = null, linkLines = null, hiLines = null;
let colorMode = 'flag';
let scale = 'ALL';
let selected = null;        // {L, i}
let activity = null;        // {bytes, meta, frame, playing}
const cam = { t: [0, 0, 0], d: 150, yaw: 0.6, pitch: 0.28, fly: null };
const cue = { scale: 150, inSys: 0, strength: 0 };
let depthCues = true;   // display choice: dim far points and soften points away from the focus distance
let DPR = 1, W = 1, H = 1, VP = new Float32Array(16), eye = [0, 0, 1];
const SIZE_UNIT = 0.045;
const FOV = (48 * Math.PI) / 180;

function layerColors(L) {
  const n = L.n, col = new Uint8Array(n * 3);
  const f = FLAG_RGB[L.flag];
  const useSrc = colorMode === 'source' && L.rgb;
  for (let i = 0; i < n; i++) {
    if (useSrc) { col[i * 3] = L.rgb[i * 3]; col[i * 3 + 1] = L.rgb[i * 3 + 1]; col[i * 3 + 2] = L.rgb[i * 3 + 2]; }
    else { col[i * 3] = f[0] * 255; col[i * 3 + 1] = f[1] * 255; col[i * 3 + 2] = f[2] * 255; }
  }
  return col;
}

function setupLayer(L) {
  const s = SYS.get(L.system), n = L.n;
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { pos[i * 3] = L.xyz[i * 3] + s.pos[0]; pos[i * 3 + 1] = L.xyz[i * 3 + 1] + s.pos[1]; pos[i * 3 + 2] = L.xyz[i * 3 + 2] + s.pos[2]; }
  let reach = 0; for (let i = 0; i < n; i++) reach = Math.max(reach, Math.hypot(L.xyz[i * 3], L.xyz[i * 3 + 1], L.xyz[i * 3 + 2]));
  L.reach = reach;
  const val = new Uint8Array(n).fill(255);
  if (L.val) for (let i = 0; i < n; i++) val[i] = Math.max(40, L.val[i]);
  const size = new Float32Array(n);
  for (let i = 0; i < n; i++) size[i] = (L.sizes ? L.sizes[i] : L.size || 2) * SIZE_UNIT;
  L.pos = pos; L.vao = gl.createVertexArray(); gl.bindVertexArray(L.vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf(pos)); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  L.colBuf = buf(layerColors(L)); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  L.valBuf = buf(val, L.t_axis ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf(size)); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  L.base = L.id === 'bigbrain-voxels' ? 0.5 : L.kind === 'voxel' ? 0.42 : L.kind === 'atom' ? 0.9 : L.kind === 'injection' ? 0.6 : L.kind === 'cell' ? 0.8 : 1.0;
  L.alpha = 0; L.hidden = false; L.ring = L.flag === 'GAP';
  LAYERS.push(L);
}
function lineVAO(xyz, alphas) {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const pb = buf(new Float32Array(xyz), gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const ab = buf(new Float32Array(alphas), gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, pb, ab, n: xyz.length / 3 };
}
function setupLines(Ln) {
  const s = SYS.get(Ln.system), n = Ln.n, xyz = new Float32Array(n * 6), a = new Float32Array(n * 2);
  for (let i = 0; i < n * 2; i++) { xyz[i * 3] = Ln.xyz[i * 3] + s.pos[0]; xyz[i * 3 + 1] = Ln.xyz[i * 3 + 1] + s.pos[1]; xyz[i * 3 + 2] = Ln.xyz[i * 3 + 2] + s.pos[2]; }
  for (let i = 0; i < n; i++) { a[i * 2] = 0.10 + 0.5 * Ln.w[i]; a[i * 2 + 1] = 0.02 + 0.2 * Ln.w[i]; }
  Ln.world = xyz; Ln.g = lineVAO(xyz, a); Ln.alpha = 0; LINES.push(Ln);
}
function setupBoxes() {
  const xyz = [], a = [];
  const E = [[0, 1], [1, 3], [3, 2], [2, 0], [4, 5], [5, 7], [7, 6], [6, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (const b of A.boxes) {
    const s = SYS.get(b.system), c = [];
    for (let i = 0; i < 8; i++) c.push([(i & 1 ? b.max : b.min)[0] + s.pos[0], (i & 2 ? b.max : b.min)[1] + s.pos[1], (i & 4 ? b.max : b.min)[2] + s.pos[2]]);
    for (const [p, q] of E) { xyz.push(...c[p], ...c[q]); a.push(1, 1); }
  }
  boxLines = lineVAO(xyz, a);
  linkLines = [];
  for (const l of A.links) {
    const p = SYS.get(l.from).pos, q = SYS.get(l.to).pos, N = 28, lx = [], la = [];
    for (let i = 0; i < N; i += 2) {
      const u = i / N, v = (i + 1) / N;
      lx.push(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u, p[0] + (q[0] - p[0]) * v, p[1] + (q[1] - p[1]) * v, p[2] + (q[2] - p[2]) * v);
      la.push(1, 1);
    }
    const g = lineVAO(lx, la); g.flag = l.flag; linkLines.push(g);
  }
  hiLines = lineVAO([0, 0, 0, 0, 0, 0], [0, 0]); hiLines.n = 0;
}

function layerTarget(L) {
  if (L.hidden) return 0;
  if (scale === 'ALL') return 1;
  if (L.flag === 'GAP') return 1;
  if (L.scale === scale || (scale === 'T' && L.t_axis)) return 1;
  if (L.kind === 'voxel') return 0.2;
  if (L.kind === 'sample' || L.kind === 'protein') return 0.5;
  return 0.06;
}
const lineTarget = (Ln) => (Ln.hidden ? 0 : scale === Ln.scale ? 1 : scale === 'ALL' ? 0.3 : 0);

// ------------------------------------------------------------------ camera
function camEye() {
  const cp = Math.cos(cam.pitch);
  return [cam.t[0] + cam.d * cp * Math.sin(cam.yaw), cam.t[1] + cam.d * Math.sin(cam.pitch), cam.t[2] + cam.d * cp * Math.cos(cam.yaw)];
}
function flyTo(t, d, opts = {}) {
  const to = { t: t.slice(), d, yaw: opts.yaw ?? cam.yaw, pitch: opts.pitch ?? cam.pitch };
  if (REDUCED || opts.instant) { Object.assign(cam, to, { fly: null }); return; }
  if (!opts.quiet) sfx('fly', { gap: 700, gain: 0.8 });
  cam.fly = { from: { t: cam.t.slice(), d: cam.d, yaw: cam.yaw, pitch: cam.pitch }, to, t0: performance.now(), dur: opts.dur || 1800 };
}
function stepFly(now) {
  const f = cam.fly; if (!f) return;
  let u = Math.min(1, (now - f.t0) / f.dur); const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  for (let i = 0; i < 3; i++) cam.t[i] = f.from.t[i] + (f.to.t[i] - f.from.t[i]) * e;
  cam.d = Math.exp(Math.log(f.from.d) + (Math.log(f.to.d) - Math.log(f.from.d)) * e);
  cam.yaw = f.from.yaw + (f.to.yaw - f.from.yaw) * e; cam.pitch = f.from.pitch + (f.to.pitch - f.from.pitch) * e;
  if (u >= 1) { cam.fly = null; writeHash(); }
}
function overview(opts) { flyTo([0, 0, -8], 150, { yaw: 0.55, pitch: 0.3, ...opts }); }
function flyToSystem(id, opts = {}) {
  const s = SYS.get(id); if (!s) return;
  const reach = Math.max(s.radius, ...LAYERS.filter((L) => L.system === id && layerTarget(L) > 0.5 && L.flag !== 'GAP').map((L) => L.reach));
  flyTo(s.pos, opts.mult ? s.radius * 3.1 * opts.mult : Math.max(s.radius * 3.1, reach * 2.6), opts);
  markSystem(id);
}
function project(p) {
  const x = VP[0] * p[0] + VP[4] * p[1] + VP[8] * p[2] + VP[12], y = VP[1] * p[0] + VP[5] * p[1] + VP[9] * p[2] + VP[13];
  const w = VP[3] * p[0] + VP[7] * p[1] + VP[11] * p[2] + VP[15];
  if (w <= 0.01) return null;
  return [(x / w * 0.5 + 0.5) * W, (1 - (y / w * 0.5 + 0.5)) * H, w];
}

// ------------------------------------------------------------------ render
function resize() {
  DPR = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
  gl.viewport(0, 0, canvas.width, canvas.height);
}
function frame(now) {
  stepFly(now);
  stepActivity(now);
  eye = camEye();
  const proj = perspective(FOV, W / H, Math.max(0.02, cam.d * 0.01), 4000);
  VP = mul(proj, lookAt(eye, cam.t, [0, 1, 0]));
  gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);

  gl.useProgram(LN); gl.uniformMatrix4fv(uLN.vp, false, VP);
  gl.uniform3f(uLN.col, 0.55, 0.62, 0.75); gl.uniform1f(uLN.alpha, 0.16); gl.bindVertexArray(boxLines.vao); gl.drawArrays(gl.LINES, 0, boxLines.n);
  for (const g of linkLines) { gl.uniform3fv(uLN.col, FLAG_RGB[g.flag] || FLAG_RGB.GAP); gl.uniform1f(uLN.alpha, 0.55); gl.bindVertexArray(g.vao); gl.drawArrays(gl.LINES, 0, g.n); }
  for (const Ln of LINES) {
    Ln.alpha += (lineTarget(Ln) - Ln.alpha) * 0.12;
    if (Ln.alpha < 0.01) continue;
    gl.uniform3fv(uLN.col, FLAG_RGB[Ln.flag]); gl.uniform1f(uLN.alpha, Ln.alpha * 0.5); gl.bindVertexArray(Ln.g.vao); gl.drawArrays(gl.LINES, 0, Ln.g.n);
  }
  if (hiLines.n) { gl.uniform3f(uLN.col, 1, 1, 1); gl.uniform1f(uLN.alpha, 0.9); gl.bindVertexArray(hiLines.vao); gl.drawArrays(gl.LINES, 0, hiLines.n); }

  gl.useProgram(PT); gl.uniformMatrix4fv(uPT.vp, false, VP);
  gl.uniform1f(uPT.px, (canvas.height / 2) / Math.tan(FOV / 2)); gl.uniform1f(uPT.focus, cam.d);
  // The cues fade out in wide views, where every system is far from the focus and dimming would hide them all.
  // When the view is centered on one system and close to it, the cues are measured against that system's radius,
  // so the far side of one brain dims and softens. Values ease between states to avoid a jump.
  let inSys = 0, scaleT = cam.d, strengthT = Math.max(0, Math.min(1, (110 - cam.d) / 80));
  for (const sy of A.systems) {
    const dx = cam.t[0] - sy.pos[0], dy = cam.t[1] - sy.pos[1], dz = cam.t[2] - sy.pos[2];
    if (dx * dx + dy * dy + dz * dz < sy.radius * sy.radius * 1.44 && cam.d < sy.radius * 8) { inSys = 1; scaleT = sy.radius; strengthT = 1; break; }
  }
  cue.scale += (scaleT - cue.scale) * 0.12; cue.inSys += (inSys - cue.inSys) * 0.12; cue.strength += (strengthT - cue.strength) * 0.12;
  const cueStrength = cue.strength; gl.uniform1f(uPT.scale, cue.scale); gl.uniform1f(uPT.inSys, cue.inSys);
  for (const L of LAYERS) {
    L.alpha += (layerTarget(L) - L.alpha) * 0.12;
    if (L.alpha < 0.01) continue;
    gl.uniform1f(uPT.alpha, L.alpha * L.base); gl.uniform1i(uPT.kind, L.ring ? 1 : 0); gl.uniform1f(uPT.cues, depthCues && !L.ring ? cueStrength : 0); gl.uniform1f(uPT.minPx, (L.ring ? 9 : L.kind === 'voxel' ? 1.6 : 2.2) * DPR);
    gl.bindVertexArray(L.vao); gl.drawArrays(gl.POINTS, 0, L.n);
  }
  gl.bindVertexArray(null);
  placeLabels();
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ labels
const labelEls = [];
function buildLabels() {
  for (const s of A.systems) {
    const n = LAYERS.filter((L) => L.system === s.id).reduce((a, L) => a + L.n, 0);
    const el = h('div', { class: 'lab', onclick: () => flyToSystem(s.id) }, s.short, h('small', {}, `${s.species} · ${fmtExtent(s.extent, s.unit)} · ${fmtN(n)} stars`));
    $('labels').append(el); labelEls.push({ el, at: () => [s.pos[0], s.pos[1] + s.radius * 1.25, s.pos[2]] });
  }
  for (const l of A.links) {
    const p = SYS.get(l.from).pos, q = SYS.get(l.to).pos;
    const el = h('div', { class: 'lab link' + (l.flag === 'GAP' ? '' : ' ' + l.flag), title: l.statement || '' }, l.label || 'no transform ingested');
    $('labels').append(el); const u = l.flag === 'GAP' ? 0.5 : 0.36; labelEls.push({ el, at: () => [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u] });
  }
}
function placeLabels() {
  for (const { el, at } of labelEls) {
    const s = project(at());
    if (!s) { el.style.display = 'none'; continue; }
    el.style.display = ''; el.style.transform = `translate(${s[0]}px, ${s[1]}px) translate(-50%, -100%)`;
    el.style.opacity = String(Math.max(0.25, Math.min(1, 60 / s[2] + 0.15)));
  }
  const r = $('reticle');
  if (selected) {
    const s = project(pointOf(selected.L, selected.i));
    r.hidden = !s; if (s) r.style.transform = `translate(${s[0]}px, ${s[1]}px)`;
  } else r.hidden = true;
}
const pointOf = (L, i) => [L.pos[i * 3], L.pos[i * 3 + 1], L.pos[i * 3 + 2]];

// ------------------------------------------------------------------ picking
function pick(mx, my) {
  let best = null, bestScore = Infinity;
  for (const L of LAYERS) {
    if (L.alpha < 0.3) continue;
    const pr = L.kind === 'voxel' ? 2.2 : 1, lim = L.ring ? 16 : 11, p = L.pos;
    for (let i = 0, n = L.n; i < n; i++) {
      const x0 = p[i * 3], y0 = p[i * 3 + 1], z0 = p[i * 3 + 2];
      const w = VP[3] * x0 + VP[7] * y0 + VP[11] * z0 + VP[15]; if (w <= 0.01) continue;
      const sx = ((VP[0] * x0 + VP[4] * y0 + VP[8] * z0 + VP[12]) / w * 0.5 + 0.5) * W - mx; if (sx > lim || sx < -lim) continue;
      const sy = (1 - ((VP[1] * x0 + VP[5] * y0 + VP[9] * z0 + VP[13]) / w * 0.5 + 0.5)) * H - my; if (sy > lim || sy < -lim) continue;
      const score = (sx * sx + sy * sy) * pr + w * 0.02;
      if (score < bestScore) { bestScore = score; best = { L, i }; }
    }
  }
  return best;
}
function starId(L, i) {
  if (L.ids) return L.ids[i];
  if (L.id_template) return L.id_template.replace('{}', L.rid ? L.rid[i] : i);
  return L.record;
}
function starLabel(L, i) {
  if (L.labels) return L.labels[i];
  if (L.kind === 'voxel' && L.rid) return `Atlas voxel in region ${L.rid[i]}`;
  if (L.kind === 'voxel') return `Voxel ${L.vox[i * 3]}, ${L.vox[i * 3 + 1]}, ${L.vox[i * 3 + 2]}: stain value ${L.stain[i]} of 255 (lower is denser)`;
  if (L.kind === 'atom') return `Residue ${i + 1}: ${L.bname} ${L.bval[i]}`;
  if (L.kind === 'activity') return `Neuron trace ${L.rid ? L.rid[i] : i}`;
  if (L.label_template) return L.label_template.replace('{}', L.rid ? L.rid[i] : i + 1);
  if (L.kind === 'synapse') return `Synapse, detector confidence ${(L.val[i] / 255).toFixed(2)}`;
  return L.label;
}

// ------------------------------------------------------------------ input
let drag = null, moved = 0, hoverRAF = 0, lastMouse = null;
canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; moved = 0; canvas.classList.add('drag'); cam.fly = null; });
canvas.addEventListener('pointermove', (e) => {
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; moved += Math.abs(dx) + Math.abs(dy);
    if (drag.pan) {
      const k = cam.d * 0.0016, cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.t[0] -= dx * k * cy; cam.t[2] += dx * k * sy; cam.t[1] += dy * k;
    } else { cam.yaw -= dx * 0.005; cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy * 0.005)); }
    $('tip').hidden = true; return;
  }
  lastMouse = [e.clientX, e.clientY];
  if (!hoverRAF) hoverRAF = requestAnimationFrame(() => {
    hoverRAF = 0; const hit = pick(lastMouse[0], lastMouse[1]), tip = $('tip');
    if (!hit) { tip.hidden = true; return; }
    tip.replaceChildren(h('span', { class: 'f ' + hit.L.flag }, hit.L.flag), starLabel(hit.L, hit.i));
    tip.hidden = false; tip.style.left = Math.min(W - 330, lastMouse[0] + 14) + 'px'; tip.style.top = lastMouse[1] + 14 + 'px';
  });
});
canvas.addEventListener('pointerup', (e) => {
  canvas.classList.remove('drag'); const wasDrag = moved > 5; drag = null;
  if (wasDrag) { writeHash(); return; }
  const hit = pick(e.clientX, e.clientY);
  if (hit) select(hit.L, hit.i); else deselect();
});
canvas.addEventListener('pointerleave', () => { $('tip').hidden = true; });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('wheel', (e) => { e.preventDefault(); cam.fly = null; cam.d = Math.max(0.3, Math.min(600, cam.d * Math.exp(e.deltaY * 0.0014))); clearTimeout(wheelT); wheelT = setTimeout(writeHash, 300); }, { passive: false });
let wheelT = 0;
canvas.addEventListener('dblclick', (e) => { const hit = pick(e.clientX, e.clientY); if (hit) flyTo(pointOf(hit.L, hit.i), Math.max(1.2, cam.d * 0.3), { dur: 1100 }); });
addEventListener('resize', resize);
addEventListener('keydown', (e) => {
  const typing = /INPUT|TEXTAREA/.test(document.activeElement?.tagName || '');
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openSearch(); return; }
  if (e.key === 'Escape') { if (anyOpen()) sfx('panel-close'); closeAll(); return; }
  if (typing) return;
  if (e.key.toLowerCase() === 'm' && !e.metaKey && !e.ctrlKey && !e.altKey) { setSound(!snd.on); return; }
  if (e.key === ' ') { e.preventDefault(); togglePlay(); }
  if (e.key === ']' || e.key === '[') { const i = STOPS.findIndex((s) => s.id === scale); const j = Math.max(0, Math.min(STOPS.length - 1, i + (e.key === ']' ? 1 : -1))); setScale(STOPS[j].id, true); }
});

// ------------------------------------------------------------------ scale rail
let STOPS = [];
const HOME = { L0: null, L1: 'hmni', L2: 'mouse', L3: 'mouse', L4: 'mouse', L5: 'h01', L6: 'mol-0', L7: 'mol-0', T: 'zapbench' };
function buildRail() {
  const count = (id) => LAYERS.filter((L) => L.flag !== 'GAP' && (L.scale === id || (id === 'T' && L.t_axis))).reduce((a, L) => a + L.n, 0)
    + LINES.filter((l) => l.scale === id).reduce((a, l) => a + l.n, 0);
  STOPS = [{ id: 'ALL', name: 'Everything', ct: A.counts.stars }, ...A.scales.map((s) => ({ id: s.id, name: SHORT[s.id], full: s.name, ct: count(s.id) }))];
  if (A.activity) STOPS.push({ id: 'T', name: 'Time', full: 'time axis: dynamics within one recording', ct: count('T') });
  const rail = $('rail');
  for (const s of STOPS) {
    rail.append(h('button', { type: 'button', role: 'tab', 'data-s': s.id, title: s.full || 'All scales', class: s.ct ? '' : 'empty', onclick: () => setScale(s.id, true) },
      h('span', { class: 'k' }, s.id === 'ALL' ? 'ALL' : s.id), h('span', { class: 'nm' }, s.name), h('span', { class: 'ct' }, s.ct ? fmtN(s.ct) : 'none')));
  }
}
const SHORT = { L0: 'Whole brain', L1: 'Regions', L2: 'Tracts', L3: 'Circuits', L4: 'Cells', L5: 'Synapses', L6: 'Molecules', L7: 'Atoms' };
function setScale(id, fly) {
  if (id !== scale) sfx('scale', { rate: 2 ** ((SCALE_SEMIS[id] ?? 0) / 12) });
  scale = id;
  for (const b of $('rail').children) { const on = b.dataset.s === id; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); }
  if (fly) { const home = SYS.has(HOME[id]) ? HOME[id] : id === 'L1' ? 'mouse' : null; if (id === 'ALL' || !home || !SYS.has(home)) overview(); else flyToSystem(home); }
  renderCaption(); writeHash();
}
function renderCaption() {
  const c = $('caption'); c.replaceChildren();
  if (scale === 'ALL') { c.append(h('b', {}, `${fmtN(A.counts.stars)} stars`), ` from ${fmtN(A.counts.records_total)} validated records, in ${A.systems.length} coordinate systems that are not registered to each other. Where systems sit on screen is a layout.`); return; }
  const stop = STOPS.find((s) => s.id === scale); const parts = [];
  for (const s of A.systems) {
    const ls = LAYERS.filter((L) => L.system === s.id && L.flag !== 'GAP' && (L.scale === scale || (scale === 'T' && L.t_axis)));
    if (!ls.length) continue;
    parts.push(`${s.label}: ` + ls.map((L) => `${fmtN(L.n)} ${L.flag.toLowerCase()}${L.placed ? '' : ' with no position'}`).join(', '));
  }
  c.append(h('b', {}, `${stop.id} ${stop.full || stop.name}. `), parts.length ? parts.join('. ') + '. ' : 'Nothing ingested at this scale yet. ');
  for (const g of A.gaps.filter((g) => g.scale === scale)) c.append(h('span', { class: 'GAP' }, 'Whole human brain: ' + g.statement + ' '));
}

// ------------------------------------------------------------------ systems list
function buildSystems() {
  const box = $('systems');
  for (const s of A.systems) {
    box.append(h('button', { class: 'sys', type: 'button', 'data-id': s.id, onclick: () => flyToSystem(s.id) },
      h('span', { class: 'arrow' }, '→'), h('span', {}, h('span', { class: 'nm' }, s.short), ' ', h('span', { class: 'ex' }, s.extent ? fmtExtent(s.extent, s.unit) : 'no extent'))));
  }
}
function markSystem(id) { for (const b of $('systems').children) b.classList.toggle('on', b.dataset.id === id); }

// ------------------------------------------------------------------ time
async function loadActivity() {
  const m = A.activity; if (!m) return;
  const bytes = await loadBytes('activity', 'data/' + m.file);
  if (bytes.length !== m.frames * m.neurons) { console.warn('activity size mismatch'); return; }
  let pred = null;
  if (m.pred_file) { try { pred = await loadBytes('activity-pred', 'data/' + m.pred_file); } catch (e) { pred = null; } if (pred && pred.length !== bytes.length) pred = null; }
  activity = { bytes, pred, mode: 'measured', meta: m, frame: 0, playing: false, last: 0, L: LAYERS.find((L) => L.id === m.layer), out: new Uint8Array(m.neurons) };
  const seg = $('t-mode');
  if (pred && m.forecast && seg) {
    seg.hidden = false;
    for (const b of seg.children) b.addEventListener('click', () => setActivityMode(b.dataset.m));
  }
  const zero = (0 - m.quantization.lo) / (m.quantization.hi - m.quantization.lo) * 255;
  activity.zero = zero;
  $('timebar').hidden = false; const r = $('t-range'); r.max = m.frames - 1;
  const total = m.timesteps_total;
  for (const c of m.conditions) $('t-bands').append(h('i', { style: `width:${((c.end - c.start) / total) * 100}%`, class: c.held_out ? 'held' : '', title: c.name }));
  r.addEventListener('input', () => { setFrame(+r.value); sfx('scrub', { gap: 70 }); });
  $('t-play').addEventListener('click', togglePlay);
  $('t-go').addEventListener('click', () => setScale('T', true));
  setFrame(0);
}
function setActivityMode(mode) {
  if (!activity || !activity.pred) return;
  activity.mode = mode;
  for (const b of $('t-mode').children) { const on = b.dataset.m === mode; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }
  // the stars change flag with what they show: the recording is MEASURED, a forecast or its error is PREDICTED
  const L = activity.L; L.flag = mode === 'measured' ? 'MEASURED' : 'PREDICTED';
  gl.bindBuffer(gl.ARRAY_BUFFER, L.colBuf); gl.bufferData(gl.ARRAY_BUFFER, layerColors(L), gl.STATIC_DRAW);
  setFrame(activity.frame); renderCaption();
  if (selected && selected.L === L) select(L, selected.i);
}
function setFrame(f) {
  if (!activity) return; const m = activity.meta; f = Math.max(0, Math.min(m.frames - 1, f | 0)); activity.frame = f;
  const out = activity.out, o = f * m.neurons, z = activity.zero, perUnit = 255 / (m.quantization.hi - m.quantization.lo);
  const mode = activity.mode, has = mode === 'measured' || !!m.forecast.frame_has_forecast[f];
  // display mapping: square root of dF/F from 0 to 0.6 (0 to 0.3 for the error view), so small changes stay visible
  if (!has) out.fill(10);
  else if (mode === 'error') { const top = 0.3 * perUnit, a = activity.bytes, b = activity.pred; for (let i = 0; i < m.neurons; i++) { const u = Math.abs(a[o + i] - b[o + i]) / top; out[i] = 14 + 241 * Math.sqrt(u > 1 ? 1 : u); } }
  else { const src = mode === 'predicted' ? activity.pred : activity.bytes, top = 0.6 * perUnit; for (let i = 0; i < m.neurons; i++) { const u = (src[o + i] - z) / top; out[i] = 20 + 235 * Math.sqrt(u < 0 ? 0 : u > 1 ? 1 : u); } }
  gl.bindBuffer(gl.ARRAY_BUFFER, activity.L.valBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
  const step = f * m.frame_stride, sec = step * m.sampling_period_seconds;
  const c = m.conditions.find((c) => step >= c.start && step < c.end);
  $('t-range').value = f;
  $('t-clock').textContent = `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(Math.floor(sec % 60)).padStart(2, '0')} of ${Math.round(m.timesteps_total * m.sampling_period_seconds / 60)} min`;
  const stim = ` · stimulus: ${c ? c.name : 'none'}${c && c.held_out ? ' (held out in the forecast test)' : ''}`;
  const lead = m.forecast ? `${Math.round(m.forecast.lead_seconds)} s` : '';
  $('t-label').textContent = !has ? `No forecast here: it needs ${lead} of earlier recording in the same stimulus${stim}`
    : mode === 'predicted' ? `PREDICTED ${lead} earlier by the mean baseline, one larval zebrafish${stim}`
    : mode === 'error' ? `PREDICTED error: gap between the recording and its ${lead} forecast${stim}`
    : `MEASURED calcium fluorescence, one larval zebrafish${stim}`;
  if (selected && selected.L === activity.L) drawTrace();
}
function togglePlay() { if (!activity) return; activity.playing = !activity.playing; if (activity.playing && snd.fx) startLoop('time-loop', SND_LEVEL.time, snd.fxOut); else stopLoop('time-loop'); $('t-play').textContent = activity.playing ? '❚❚' : '▶'; $('t-play').setAttribute('aria-label', activity.playing ? 'Pause' : 'Play recorded activity'); }
function stepActivity(now) {
  if (!activity || !activity.playing || now - activity.last < 60) return;
  activity.last = now; setFrame(activity.frame + 1 >= activity.meta.frames ? 0 : activity.frame + 1);
}

// ------------------------------------------------------------------ evidence panel
// Evidence comes from the local record server when there is one, else from static files built by
// pipelines/build_site.py, else from data packed inside the page (the single-file build).
// All three hold the same answer for a given id.
let apiDown = !!EMB('atlas'); const recCache = new Map();
function recBucket(id) {
  let hsh = 0x811c9dc5;
  for (const b of new TextEncoder().encode(id)) hsh = Math.imul(hsh ^ b, 0x01000193) >>> 0;
  return (hsh % 256).toString(16).padStart(2, '0');
}
async function fetchRecord(id) {
  if (!apiDown) {
    try {
      const r = await fetch('api/record?id=' + encodeURIComponent(id));
      const json = (r.headers.get('content-type') || '').includes('json');
      if (r.ok && json) return await r.json();
      if (r.status === 404 && json) return null;
    } catch (e) { /* fall through to the static files */ }
    apiDown = true;
  }
  const exp = id.startsWith('exp:zapbench:neuron:');
  const key = exp ? 'exp-zapbench' : recBucket(id);
  if (!recCache.has(key)) recCache.set(key, loadJSON('rec-' + key, `data/rec/${key}.json`));
  let group;
  try { group = await recCache.get(key); } catch (e) { recCache.delete(key); throw e; }
  return exp ? { ...group, trace_index: Number(id.split(':').pop()) } : group[id] || null;
}
function deselect() { if (selected) sfx('deselect'); selected = null; hiLines.n = 0; $('evidence').hidden = true; }
function setHighlight(L, i) {
  hiLines.n = 0;
  const Ln = LINES.find((l) => l.points_layer === L.id); if (!Ln) return;
  const xyz = [], a = [];
  for (let k = 0; k < Ln.n; k++) if (Ln.src[k] === i) { for (let j = 0; j < 6; j++) xyz.push(Ln.world[k * 6 + j]); a.push(0.9, 0.25 + 0.6 * Ln.w[k]); }
  gl.bindBuffer(gl.ARRAY_BUFFER, hiLines.pb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(xyz), gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, hiLines.ab); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.DYNAMIC_DRAW);
  hiLines.n = xyz.length / 3;
}
async function select(L, i) {
  if (!selected || selected.L !== L || selected.i !== i) sfx('select');
  selected = { L, i }; setHighlight(L, i);
  $('layers-panel').hidden = true; $('btn-layers').setAttribute('aria-expanded', 'false');
  const body = $('ev-body'), sys = SYS.get(L.system), id = starId(L, i);
  $('evidence').hidden = false;
  const head = [
    h('div', { class: 'eyebrow' }, `${L.scale === 'GAP' ? (L.scales?.[i] || '') : L.scale} · ${sys.label}`),
    h('div', { class: 'ev-title' }, starLabel(L, i)),
    h('div', { class: 'tags' }, h('span', { class: 'tag flag ' + L.flag }, L.flag), h('span', { class: 'tag' }, sys.species), h('span', { class: 'tag' }, L.placed ? 'placed at source coordinates' : 'no position: shell layout')),
    h('div', { class: 'callout' + (L.flag === 'GAP' ? ' gap' : L.flag === 'PREDICTED' ? ' warn' : '') }, FLAG_TEXT[L.flag] + ' ' + (L.note || '')),
    sys.sample && ['voxel', 'sample', 'atom', 'activity', 'synapse'].includes(L.kind) ? h('div', { class: 'callout' }, 'Sample: ' + sys.sample) : null,
    h('div', { class: 'ev-actions' }, h('button', { type: 'button', onclick: () => flyTo(pointOf(L, i), Math.max(1.5, sys.radius * 0.9), { dur: 1200 }) }, 'Fly here'),
      h('button', { type: 'button', onclick: () => flyToSystem(L.system) }, 'Show whole system')),
  ].filter(Boolean);
  body.replaceChildren(...head, h('p', { class: 'dim' }, 'Loading the record…'));
  let data = null, err = null;
  try { data = await fetchRecord(id); if (!data) err = 'not found'; } catch (e) { err = 'The evidence for this record could not be loaded.'; }
  if (!selected || selected.L !== L || selected.i !== i) return;
  body.replaceChildren(...head);
  if (L.kind === 'activity') { body.append(h('h3', {}, 'Recorded trace'), h('canvas', { class: 'trace', id: 'trace' }), h('p', { class: 'dim' }, 'dF/F for this neuron across the session, every 4th timestep. Blue is the recording. Amber is the forecast, broken where none exists. The white line is the scrubber. In the scene, brightness follows the square root of dF/F between 0 and 0.6. Fluorescence is a slow, indirect proxy for firing.')); drawTrace(); }
  if (err) { body.append(h('div', { class: 'callout gap' }, err)); return; }
  if (data.experiment) return renderExperiment(body, data);
  const rec = data.record;
  if (L.kind === 'voxel' || L.kind === 'atom') body.append(h('div', { class: 'callout' }, L.kind === 'atom' ? 'This star is one residue of the structure file. The record below is the structure asset it was read from.' : L.rid ? 'This star is one atlas voxel. The record below is the region the atlas assigns it to.' : 'This star is one voxel. The record below is the volume it was read from.'));
  renderRecord(body, rec, data);
}
function kv(pairs) { const dl = h('dl', { class: 'kv' }); for (const [k, v] of pairs) if (v != null && v !== '') dl.append(h('dt', {}, k), h('dd', {}, v)); return dl; }
function link(url) { return /^https?:\/\//.test(url || '') ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, url) : (url || null); }
function uncText(u) { if (!u) return null; return [u.kind, u.value != null ? fmtVal(u.value) : '', u.unit || '', u.note ? '· ' + u.note : ''].filter(Boolean).join(' '); }
function valuesTable(values) {
  const t = h('table', { class: 'vals' });
  for (const v of values) t.append(h('tr', {}, h('td', {}, v.property, v.note ? h('span', { class: 'u' }, v.note) : null, v.gap ? h('span', { class: 'u GAP' }, v.gap.statement) : null, v.uncertainty && v.uncertainty.kind !== 'not_applicable' ? h('span', { class: 'u' }, 'uncertainty: ' + uncText(v.uncertainty)) : null),
    h('td', { class: 'v' }, fmtVal(v.value), v.unit ? ' ' + v.unit : ''), h('td', {}, h('span', { class: 'chip ' + (v.flag || '') }, v.flag || ''))));
  return t;
}
function renderRecord(body, rec, data) {
  if (rec.statement) body.append(h('h3', {}, 'What is not known'), h('p', {}, rec.statement));
  if (rec.open_questions?.length) body.append(h('h3', {}, 'Open questions'), h('ul', {}, rec.open_questions.map((q) => h('li', {}, q))));
  if (rec.gap) body.append(h('div', { class: 'callout gap' }, rec.gap.statement, rec.gap.would_fill ? ' What would fill it: ' + rec.gap.would_fill : ''));
  const ad = rec.address;
  body.append(h('h3', {}, 'Record'), kv([
    ['id', h('span', { class: 'mono' }, rec.id)], ['type', [rec.record_type, rec.type || rec.asset_kind].filter(Boolean).join(' · ')],
    ['species', rec.species ? `${rec.species.name} (${rec.species.common})` : null], ['scale', rec.scale], ['sample', rec.sample?.statement],
    ['method', rec.method?.label], ['uncertainty', uncText(rec.uncertainty)],
    ['address', ad ? [ad.space?.replace('na:space:', ''), ad.kind, ad.point ? `${ad.point.map((v) => +v.toFixed(1)).join(', ')} ${ad.unit}` : '', ad.note].filter(Boolean).join(' · ') : null],
    ['time', rec.t ? [rec.t.axis, rec.t.as_published || rec.t.note].filter(Boolean).join(' · ') : null],
  ]));
  const attrs = Object.entries(rec.attrs || {}).filter(([, v]) => v != null && typeof v !== 'object');
  if (attrs.length) body.append(h('h3', {}, 'As published'), kv(attrs.map(([k, v]) => [k.replaceAll('_', ' '), String(v)])));
  if (rec.values?.length) body.append(h('h3', {}, 'Values'), valuesTable(rec.values));
  for (const o of data.observations || []) body.append(h('h3', {}, 'Observation · ' + (o.method?.label || o.id.split(':').pop())), valuesTable(o.values || []));
  if (data.unknowns?.length) { body.append(h('h3', {}, 'Open questions about this')); for (const u of data.unknowns) body.append(h('div', { class: 'callout gap' }, u.statement)); }
  if (data.edges?.total) {
    body.append(h('h3', {}, `Links (${fmtN(data.edges.total)}): ` + Object.entries(data.edges.by_type).map(([k, v]) => `${v} ${k.replaceAll('_', ' ')}`).join(', ')));
    for (const e of data.edges.items) { const other = e.src === rec.id ? e.dst_label || e.dst : e.dst === rec.id ? e.src_label || e.src : `${e.src_label || e.src} → ${e.dst_label || e.dst}`; const v = e.values?.[0];
      body.append(h('div', { class: 'edge' }, h('span', {}, `${e.type.replaceAll('_', ' ')}: ${other}`), v ? h('span', { class: 'mono' }, `${fmtVal(v.value)} ${v.unit || ''}`) : null)); }
    if (data.edges.total > data.edges.items.length) body.append(h('p', { class: 'dim' }, `Showing the ${data.edges.items.length} largest.`));
  }
  if (data.assets?.length) { body.append(h('h3', {}, 'Data held for this')); for (const a of data.assets) body.append(h('div', { class: 'edge' }, h('span', {}, a.label), h('span', { class: 'chip ' + a.flag }, a.flag))); }
  const p = rec.provenance || {};
  body.append(h('h3', {}, 'Provenance'), kv([
    ['dataset', p.dataset], ['source', link(p.source_url)], ['retrieved', p.retrieved_at], ['sha256', p.sha256 ? h('span', { class: 'mono', title: p.sha256 }, p.sha256.slice(0, 16) + '…') : null],
    ['license', p.license], ['version', p.version], ['citation', p.citation], ['locator', p.locator], ['pipeline', p.pipeline],
  ]));
  body.append(h('details', {}, h('summary', {}, 'Raw record'), h('pre', {}, JSON.stringify(rec, null, 1))));
}
function renderExperiment(body, data) {
  const e = data.experiment, d = e.dataset || {};
  body.append(h('h3', {}, 'Experiment'), kv([['id', e.experiment_id], ['trace index', data.trace_index], ['species', e.species], ['scale', e.scale], ['measurement', d.measurement]]),
    h('h3', {}, 'Flags'), kv(Object.entries(e.flags || {}).map(([k, v]) => [k.replaceAll('_', ' '), v])),
    h('div', { class: 'callout warn' }, A.activity.forecast_note),
    ...(A.activity.forecast && selected ? [h('h3', {}, 'Forecast for this neuron'), kv([
      ['baseline', A.activity.forecast.baseline], ['definition', A.activity.forecast.definition],
      ['lead', `${A.activity.forecast.lead_steps} steps, ${A.activity.forecast.lead_seconds} s`],
      ['this neuron: mean absolute error', selected.L.mae ? `${selected.L.mae[selected.i]} dF/F · PREDICTED` : null],
      ['all drawn neurons', `mean ${A.activity.forecast.per_neuron_mae.mean.toFixed(4)}, median ${A.activity.forecast.per_neuron_mae.median.toFixed(4)}, range ${A.activity.forecast.per_neuron_mae.min.toFixed(4)} to ${A.activity.forecast.per_neuron_mae.max.toFixed(4)}`],
      ['what the error is', A.activity.forecast.per_neuron_mae.definition],
      ['check', `${A.activity.forecast.check.what}: largest gap from cycle 1 is ${A.activity.forecast.check.max_abs_gap.toExponential(1)} (${A.activity.forecast.check.passes ? 'passes' : 'FAILS'})`],
      ['where a forecast exists', A.activity.forecast.exists_where], ['log', A.activity.forecast.experiment]])] : []),
    h('h3', {}, 'Provenance'), kv([['dataset', d.registry_id], ['source', link(d.url)], ['license', d.license], ['version', d.version], ['format', d.format], ['metadata sha256', d.metadata_sha256 ? h('span', { class: 'mono' }, d.metadata_sha256.slice(0, 16) + '…') : null], ['log', A.activity.experiment]]));
  if (Array.isArray(e.caveats)) body.append(h('h3', {}, 'Caveats'), h('ul', {}, e.caveats.slice(0, 6).map((c) => h('li', {}, typeof c === 'string' ? c : JSON.stringify(c)))));
}
function drawTrace() {
  const c = $('trace'); if (!c || !activity || !selected) return;
  const w = (c.width = c.clientWidth * 2), ht = (c.height = c.clientHeight * 2), g = c.getContext('2d'), m = activity.meta, i = selected.i;
  g.clearRect(0, 0, w, ht); g.strokeStyle = 'rgba(184,220,255,.9)'; g.lineWidth = 1.5; g.beginPath();
  for (let f = 0; f < m.frames; f++) { const y = ht - 6 - (activity.bytes[f * m.neurons + i] / 255) * (ht - 12); f ? g.lineTo((f / m.frames) * w, y) : g.moveTo(0, y); }
  g.stroke();
  if (activity.pred && m.forecast) {   // the forecast in amber, broken where none exists
    g.strokeStyle = 'rgba(255,190,90,.85)'; g.lineWidth = 1.2; g.beginPath(); let pen = false;
    for (let f = 0; f < m.frames; f++) {
      if (!m.forecast.frame_has_forecast[f]) { pen = false; continue; }
      const y = ht - 6 - (activity.pred[f * m.neurons + i] / 255) * (ht - 12), x = (f / m.frames) * w;
      pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true;
    }
    g.stroke();
  }
  g.fillStyle = '#fff'; g.fillRect((activity.frame / m.frames) * w, 0, 2, ht);
}

// ------------------------------------------------------------------ layers panel
function buildLayersPanel() {
  $('legend').replaceChildren(...Object.keys(FLAG_RGB).map((f) => h('span', { class: 'chip ' + f, title: FLAG_TEXT[f] }, h('span', { class: 'dot' }), f, ' ', fmtN(A.counts.by_flag[f] || 0))));
  const list = $('layer-list'); list.replaceChildren();
  for (const s of A.systems) {
    list.append(h('div', { class: 'grp' }, s.label));
    for (const L of [...LAYERS.filter((L) => L.system === s.id), ...LINES.filter((l) => l.system === s.id)]) {
      const cb = h('input', { type: 'checkbox', checked: true, 'aria-label': 'Show ' + L.label, onchange: (e) => { L.hidden = !e.target.checked; } });
      list.append(h('label', { class: 'lay' }, cb, h('span', { class: 't' }, L.label, ' ', h('span', { class: 'chip ' + L.flag }, h('span', { class: 'dot' }))), h('span', { class: 'n' }, `${L.scale === 'GAP' ? '' : L.scale + ' · '}${fmtN(L.n)}`),
        h('span', { class: 'note' }, L.placed === false ? h('span', { class: 'un' }, 'No position. ') : null, L.note || '')));
    }
  }
}
function setMode(m) {
  colorMode = m; $('mode-flag').classList.toggle('on', m === 'flag'); $('mode-source').classList.toggle('on', m === 'source');
  for (const L of LAYERS) { gl.bindBuffer(gl.ARRAY_BUFFER, L.colBuf); gl.bufferData(gl.ARRAY_BUFFER, layerColors(L), gl.STATIC_DRAW); }
}

// ------------------------------------------------------------------ gap map
function buildGapMap() {
  const C = A.coverage, m = C.metrics || {};
  $('gap-sub').textContent = `${C.cells.length} cells: scale by species by kind of data. A cell's status is derived from records and the source registry, never typed in. UNKNOWN means nobody has checked yet. GAP means the measurement does not exist.`;
  const counts = {}; for (const c of C.cells) counts[c.status] = (counts[c.status] || 0) + 1;
  $('gap-legend').replaceChildren(...Object.entries(C.legend).map(([k, v]) => h('span', { title: v }, h('i', { class: 'sw st-' + k }), `${k} ${counts[k] || 0}`)));
  const grid = $('gap-grid'); grid.replaceChildren(h('div', { class: 'hd' }, 'Scale'), ...C.axes.species.map((s) => h('div', { class: 'hd' }, s.label)));
  for (const sc of C.axes.scales) {
    grid.append(h('div', { class: 'rw' }, h('b', {}, sc.id), sc.name));
    for (const sp of C.axes.species) {
      const cell = h('div', { class: 'tiles' });
      for (const md of C.axes.modalities[sc.id] || []) {
        const c = C.cells.find((c) => c.scale === sc.id && c.species === sp.id && c.modality === md.id); if (!c) continue;
        cell.append(h('button', { type: 'button', class: 'tile st-' + c.status, title: `${md.label}: ${c.status}`, 'aria-label': `${sc.id} ${sp.label} ${md.label}: ${c.status}`, onclick: (e) => { grid.querySelectorAll('.sel').forEach((x) => x.classList.remove('sel')); e.currentTarget.classList.add('sel'); showCell(c, sc, sp, md); } }));
      }
      grid.append(cell);
    }
  }
  const starOf = (id) => { for (const L of LAYERS) { const i = L.ids ? L.ids.indexOf(id) : -1; if (i >= 0) return { L, i }; } return null; };
  const go = (id) => { const s = starOf(id); if (!s) return; $('gapmap').hidden = true; flyToSystem(s.L.system, { mult: 2.6 }); select(s.L, s.i); };
  $('gap-list').replaceChildren(...A.gaps.map((g) => h('div', { class: 'item' }, h('span', { class: 'mono' }, `${g.scale} · ${g.property}`), h('button', { type: 'button', onclick: () => go(g.id) }, g.statement))));
  $('unk-list').replaceChildren(...A.unknowns.map((u) => h('div', { class: 'item' }, h('span', { class: 'mono' }, `${u.scale || ''} · ${u.id.replace('na:unknown:', '')}`), h('button', { type: 'button', onclick: () => go(u.id) }, u.statement))));
  $('con-list').replaceChildren(...A.contradictions.map((c) => h('div', { class: 'item' }, h('span', { class: 'mono' }, `${c.id} · ${c.status}`), `${c.topic}: ${c.values_seen}`)));
}
function showCell(c, sc, sp, md) {
  const d = $('gap-detail'); d.replaceChildren(h('b', {}, `${sc.id} ${sc.name} · ${sp.label} · ${md.label}: `), h('span', {}, `${c.status}. ${A.coverage.legend[c.status] || ''} ${c.n_records ? fmtN(c.n_records) + ' records.' : ''}`));
  if (c.whole_brain_gap) d.append(h('div', { class: 'callout gap' }, typeof c.whole_brain_gap === 'string' ? c.whole_brain_gap : c.whole_brain_gap.statement || JSON.stringify(c.whole_brain_gap)));
  for (const s of c.sources || []) d.append(h('div', { class: 'src' }, h('span', { class: 'mono' }, s.status), h('span', {}, h('b', {}, (s.dataset || '').replace('na:dataset:', '')), ` · ${s.extent || ''} · license: ${s.license || 'not stated'}${s.note ? ' · ' + s.note : ''}`)));
  if (!(c.sources || []).length) d.append(h('p', { class: 'dim' }, 'No source registered for this cell.'));
}

// ------------------------------------------------------------------ search
let INDEX = [], resSel = 0, resItems = [];
function buildIndex() {
  for (const s of A.systems) INDEX.push({ label: s.label, sub: 'system', sys: s.id });
  for (const L of LAYERS) if (L.labels) for (let i = 0; i < L.n; i++) INDEX.push({ label: L.labels[i], sub: `${L.scale} · ${SYS.get(L.system).species}`, L, i });
}
function openSearch() { closeAll(); sfx('panel-open'); $('search').hidden = false; $('q').value = ''; runSearch(); $('q').focus(); }
function runSearch() {
  const q = $('q').value.trim().toLowerCase(); resSel = 0;
  resItems = (q ? INDEX.filter((e) => e.label && e.label.toLowerCase().includes(q)) : INDEX.filter((e) => e.sys)).slice(0, 40);
  $('results').replaceChildren(...resItems.map((e, k) => h('button', { type: 'button', class: 'res' + (k === 0 ? ' on' : ''), onclick: () => chooseResult(k) }, h('span', {}, e.label), h('span', {}, e.sub))));
  if (!resItems.length) $('results').append(h('p', { class: 'dim', style: 'padding:10px 12px' }, 'No record label matches. Search covers names of regions, samples, cells and systems.'));
}
function chooseResult(k) {
  const e = resItems[k]; if (!e) return; $('search').hidden = true;
  if (e.sys) return flyToSystem(e.sys);
  if (e.L.alpha < 0.3 && scale !== 'ALL') setScale(e.L.scale === 'GAP' ? 'ALL' : e.L.scale, false);
  flyTo(pointOf(e.L, e.i), SYS.get(e.L.system).radius * 1.6, { dur: 1400 }); select(e.L, e.i);
}
$('q').addEventListener('input', runSearch);
$('q').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); resSel = Math.max(0, Math.min(resItems.length - 1, resSel + (e.key === 'ArrowDown' ? 1 : -1))); [...$('results').children].forEach((b, k) => { b.classList.toggle('on', k === resSel); if (k === resSel) b.scrollIntoView({ block: 'nearest' }); }); }
  if (e.key === 'Enter') chooseResult(resSel);
});

// ------------------------------------------------------------------ improvement log view
function buildLog() {
  const G = A.improvements; if (!G) { $('btn-log').hidden = true; return; }
  const F = G.fetches, sc = F.scout;
  const totalReq = F.by_day.reduce((a, d) => a + d[1], 0);
  $('lg-sub').textContent = G.note;
  const body = $('lg-body'); body.replaceChildren();
  const card = (b, t) => h('div', { class: 'st-card' }, h('b', {}, b), h('span', {}, t));
  const last = G.cycles.find((c) => c.records != null) || {};
  body.append(h('div', { class: 'st-env' },
    card(`${G.cycles.length} cycles`, `${G.cycles_ok} passed, ${G.cycles_failed} failed and rolled back`),
    card(`${fmtN(last.records || 0)} records`, `${last.errors === 0 ? '0 validation errors' : (last.errors ?? '?') + ' validation errors'} at the last logged cycle`),
    card(`${fmtN(totalReq)} logged requests`, `${F.ingest.length} ingested sources, ${fmtN(sc.requests)} source-search requests`),
    card(`${sc.refused_by_robots} refusals obeyed`, 'requests not sent because robots rules said no'),
    card(`${G.decisions.total} decisions`, 'each recorded with its reason')));
  const maxDay = Math.max(1, ...F.by_day.map((d) => d[1]));
  body.append(h('h3', {}, 'Requests per day'),
    h('div', { class: 'lg-days' }, F.by_day.map(([day, n]) => h('div', { class: 'lg-day', title: `${day}: ${n} requests` },
      h('i', { style: `height:${Math.max(3, Math.round(60 * n / maxDay))}px` }), h('small', {}, day.slice(5)), h('small', {}, String(n))))));
  const delta = (v, good) => v == null || v === 0 ? '' : h('span', { class: 'lg-d ' + ((v > 0) === good ? 'up' : 'dn') }, (v > 0 ? '+' : '') + fmtN(v));
  body.append(h('h3', {}, 'Cycles, newest first'),
    h('div', { class: 'lg-rows' }, G.cycles.map((c) => h('div', { class: 'lg-row' + (c.status === 'OK' ? '' : ' bad') },
      h('span', { class: 'lg-t' }, (c.at || '').replace('T', ' ').replace('Z', ' UTC')),
      h('span', { class: 'lg-s' }, c.status === 'OK' ? 'passed' : 'failed' + (c.failed_step ? ' at ' + c.failed_step : '')),
      h('span', { class: 'lg-n' }, c.note || 'no note'),
      h('span', { class: 'lg-m' }, c.records != null ? [fmtN(c.records), ' records ', delta(c.d_records, true)] : ''),
      h('span', { class: 'lg-m' }, c.unknown_cells != null ? [String(c.unknown_cells), ' unassessed ', delta(c.d_unknown, false)] : '')))));
  body.append(h('h3', {}, 'What was fetched'),
    h('p', { class: 'dim' }, `Source search: ${fmtN(sc.requests)} requests to ${sc.hosts} hosts, ${fmtN(sc.saved)} pages saved, ${sc.refused_by_robots} not sent because of robots rules, ${sc.http_errors} refused or failed by the server, ${sc.withdrawn} snapshots later removed as unused. Reading notes: ${fmtN(F.reading.requests)} requests across ${F.reading.topics.length} topics.`),
    h('div', { class: 'lg-rows' }, F.ingest.map((s) => h('div', { class: 'lg-row src' },
      h('span', { class: 'lg-t' }, (s.last || '').replace('T', ' ').replace('Z', ' UTC')),
      h('span', { class: 'lg-s' }, s.source),
      h('span', { class: 'lg-n' }, s.hosts.join(', ')),
      h('span', { class: 'lg-m' }, `${s.requests} files`),
      h('span', { class: 'lg-m' }, s.bytes > 1e6 ? (s.bytes / 1e6).toFixed(1) + ' MB' : Math.round(s.bytes / 1e3) + ' kB')))));
  body.append(h('h3', {}, 'Latest decisions'),
    h('div', { class: 'lg-rows' }, G.decisions.latest.map((d) => h('div', { class: 'lg-row dec' },
      h('span', { class: 'lg-t' }, d.date), h('span', { class: 'lg-s' }, d.id), h('span', { class: 'lg-n' }, d.decision)))));
  body.append(h('h3', {}, 'Roles'),
    h('p', { class: 'dim' }, 'These are roles a session takes on, not programs that keep running.'),
    h('div', { class: 'st-env' }, G.roles.map((r) => card(r.name, r.does))));
}

// ------------------------------------------------------------------ data structure view
function findStar(id) { for (const L of LAYERS) { const i = L.ids ? L.ids.indexOf(id) : L.record === id ? 0 : -1; if (i >= 0) return { L, i }; } return null; }
function buildStructure() {
  const S = A.structure; if (!S) { $('btn-structure').hidden = true; return; }
  const total = S.record_types.reduce((a, r) => a + r.count, 0);
  $('st-sub').textContent = `Schema v${S.schema_version}. ${fmtN(total)} records from ${Object.keys(S.counts.dataset || {}).length} sources share one shape, so a mouse cell, a human region and a zebrafish recording can be searched, compared and checked the same way.`;
  const body = $('st-body'); body.replaceChildren();
  body.append(h('h3', {}, 'What every value carries'),
    h('div', { class: 'st-env' }, S.envelope.map(([k, v]) => h('div', { class: 'st-card' }, h('b', {}, k), h('span', {}, v)))));
  const detail = h('div', { class: 'st-detail' });
  const show = (r) => {
    for (const b of cards.children) b.classList.toggle('on', b.dataset.t === r.type);
    const ex = r.example, hit = ex ? findStar(ex.id) : null;
    detail.replaceChildren(
      h('div', { class: 'st-fields' },
        h('div', {}, h('h3', {}, 'Always present'), h('div', { class: 'st-chips' }, r.required.map((f) => h('span', { class: 'tag' }, f)))),
        h('div', {}, h('h3', {}, 'When it applies'), h('div', { class: 'st-chips' }, r.optional.map((f) => h('span', { class: 'tag dimtag' }, f))))),
      ex ? h('h3', {}, 'A real record of this type') : null,
      ex ? h('div', { class: 'st-ex' }, h('span', { class: 'mono' }, ex.id), ex.flag ? h('span', { class: 'tag flag ' + ex.flag }, ex.flag) : null,
        hit ? h('button', { type: 'button', onclick: () => { $('structure').hidden = true; flyToSystem(hit.L.system); select(hit.L, hit.i); } }, 'Show it in the map') : null) : null,
      ex ? h('pre', { class: 'st-json', tabindex: '0' }, JSON.stringify(ex, null, 2)) : h('p', { class: 'dim' }, 'No record of this type yet.'));
  };
  const cards = h('div', { class: 'st-types' }, S.record_types.map((r) => h('button', { type: 'button', class: 'st-card st-type', 'data-t': r.type, onclick: () => show(r) },
    h('b', {}, r.type), h('span', { class: 'mono' }, fmtN(r.count)), h('span', {}, r.purpose))));
  body.append(h('h3', {}, 'Six record types'), cards, detail);
  show(S.record_types[0]);

  body.append(h('h3', {}, 'How records point at each other'),
    h('div', { class: 'st-links' }, S.links.map(([from, via, to, why]) => h('div', { class: 'st-link' }, h('b', {}, from), h('span', { class: 'mono via' }, via + ' →'), h('b', {}, to), h('span', { class: 'dim' }, why)))));

  const ent = S.record_types.find((r) => r.type === 'entity')?.example, uri = ent?.address?.uri;
  if (uri) {
    const m = /^na:\/\/([^/]+)\/([^/]+)\/([^/]+)\/(.+)$/.exec(uri);
    if (m) body.append(h('h3', {}, 'An address'),
      h('div', { class: 'st-uri' }, h('span', { class: 'mono dim' }, 'na://'),
        [['species', m[1], 'NCBI taxon number'], ['space', m[2], 'coordinate system'], ['scale', m[3], 'L0 to L7'], ['locator', m[4], 'the thing inside that space']].map(([k, v, why], i) =>
          h('span', { class: 'st-seg' }, i ? h('span', { class: 'mono dim' }, '/') : null, h('span', { class: 'st-part' }, h('span', { class: 'mono' }, v), h('small', {}, `${k}: ${why}`))))),
      h('p', { class: 'dim' }, 'Two records are in the same place only if species, space and scale all match, or a transform record joins their spaces.'));
  }

  const flagRow = (f) => h('span', { class: 'chip ' + f }, h('span', { class: 'dot' }), f);
  const mk = h('table', { class: 'st-table' }, h('thead', {}, h('tr', {}, h('th', {}, 'How a value was made'), h('th', {}, 'Flags it may carry'))),
    h('tbody', {}, Object.entries(S.flags_by_method_kind).map(([k, fs]) => h('tr', {}, h('td', { class: 'mono' }, k.replaceAll('_', ' ')), h('td', {}, fs.map(flagRow))))));
  const cnt = (obj) => h('div', { class: 'st-chips' }, Object.entries(obj || {}).map(([k, n]) => h('span', { class: 'tag' }, `${k} ${fmtN(n)}`)));
  body.append(h('div', { class: 'cols' },
    h('div', {}, h('h3', {}, 'The method decides the flag'), mk, h('p', { class: 'dim' }, 'The validator rejects a record whose flag its method cannot produce. A model output can never be stored as MEASURED.')),
    h('div', {}, h('h3', {}, 'Flags over all values'), cnt(S.counts.value_flag), h('h3', {}, 'Flags over records'), cnt(S.counts.record_flag),
      h('h3', {}, 'Kinds of thing'), cnt(S.counts.entity_type), h('h3', {}, 'Kinds of relation'), cnt(S.counts.edge_type),
      h('h3', {}, 'Why something can be a GAP'), h('div', { class: 'st-chips' }, S.gap_reasons.map((g) => h('span', { class: 'tag dimtag' }, g.replaceAll('_', ' ').toLowerCase()))))));

  const linkText = { identity: 'root frame for its species', transform: 'transform record exists', not_spatial: 'not a place in a brain', gap: 'no transform known', available_not_ingested: 'transform exists, not ingested' };
  body.append(h('h3', {}, 'Coordinate spaces'),
    h('table', { class: 'st-table' }, h('thead', {}, h('tr', {}, h('th', {}, 'Space'), h('th', {}, 'Unit'), h('th', {}, 'Link to the species root frame'))),
      h('tbody', {}, S.spaces.map((s) => h('tr', {}, h('td', {}, s.label, h('div', { class: 'mono dim' }, s.id)), h('td', { class: 'mono' }, s.unit || ''),
        h('td', { class: s.link === 'gap' ? 'GAP' : '' }, linkText[s.link] || s.link || 'not stated'))))));
}

// ------------------------------------------------------------------ journey
let J = [], jAt = -1;
function buildJourney() {
  const n = (id) => (LAYERS.find((L) => L.id === id) || { n: 0 }).n, ln = (id) => (LINES.find((L) => L.id === id) || { n: 0 }).n;
  const S = (id) => SYS.get(id);
  J = [
    { t: 'The map so far', s: 'ALL', go: () => overview(), x: `${fmtN(A.counts.stars)} stars in ${A.systems.length} coordinate systems. Each star is a record with a source, a method and a flag. Blue-white was measured, amber was predicted by a model, violet is an atlas or average, and red rings mark what does not exist. The dark between systems is real: these datasets are not registered to each other.` },
    { t: 'One human brain', s: 'L0', sys: 'human', x: `This is BigBrain: one donor's brain, sectioned and stained for cell bodies, shown here at ${fmtN(n('bigbrain-voxels'))} coarse voxels. It is the only whole human brain geometry ingested so far. It shows where tissue is, not what any cell does.` },
    { t: 'An atlas of an average brain', s: 'L1', sys: 'hmni', mult: 1.25, x: `Beside BigBrain floats a second human brain: region boundaries an anatomist drew on an MRI template averaged from 152 people. ${fmtN(n('hmni-regions') / 2)} structures have geometry here, each drawn once per side at the centroid of its voxels. It is violet because it is a convention about an average head, not a measurement of one person. The dashed line to BigBrain marks a published transform that is not ingested.` },
    { t: 'Names without places', s: 'L1', sys: 'hmni', mult: 2.5, x: `The shells hold ${fmtN(n('hmni-regions-unplaced') + n('human-regions'))} human region names that still have no place: ${fmtN(n('hmni-regions-unplaced'))} the 3D atlas does not label, and ${fmtN(n('human-regions'))} from an older ontology with no geometry at all. They stay on shells until a finer registered parcellation places them.` },
    { t: 'What does not exist', s: 'ALL', sys: 'human', mult: 2.9, x: `The ${A.gaps.length} red rings are GAP records. No whole human brain has been mapped at synapse resolution, at single-cell resolution, or at atomic resolution. Click a ring to read exactly what is missing and what would fill it.` },
    { t: 'One cubic millimeter', s: 'L5', sys: 'h01', x: `H01 is a sample of temporal cortex from one patient: ${fmtExtent(S('h01').extent, 'um')}. The amber stars are ${fmtN(n('h01-synapses'))} machine-detected synapses from the start of one export file. The red dashed line says no transform from this sample into a human reference brain has been ingested.` },
    { t: 'A modeled mouse brain', s: 'L1', sys: 'mouse', x: `The mouse atlas is a population average with ${fmtN(n('mouse-regions'))} placed regions. It is violet because it is a convention, not a measurement of one animal. Switch Layers to source colors to see the atlas's own palette.` },
    { t: 'Measured wiring', s: 'L2', sys: 'mouse', x: `${fmtN(n('mouse-injections-L2'))} tracer injections, one mouse each, with ${fmtN(ln('mouse-projections-L2'))} measured projections. A line joins an injection site to a region where signal was found. It is not the path of an axon. Click an injection to light its projections.` },
    { t: 'Single cells', s: 'L4', sys: 'mouse', x: `${fmtN(n('mouse-cells'))} mouse neurons recorded one at a time, drawn at their published soma coordinates. Click one for its measured electrical properties. The ${fmtN(n('human-cells'))} human cells in the same dataset have no coordinates. They sit on a shell around the human atlas, each joined by a line to the structure it was recorded in.` },
    { t: 'A brain in time', s: 'T', sys: 'zapbench', play: true, x: A.activity ? `One larval zebrafish, about ${Math.round(A.activity.timesteps_total * A.activity.sampling_period_seconds / 60)} minutes of recording. The faint amber stars are all ${fmtN(A.activity.neurons_total)} putative neurons at the positions an automated segmentation gives them. ${fmtN(A.activity.neurons)} of them glow with their recorded calcium fluorescence. Use Recorded, Forecast and Gap on the time bar to compare the recording with a simple forecast made ${Math.round(A.activity.forecast?.lead_seconds || 0)} seconds earlier. This is a measurement of light, not of thought.` : 'No recording is on disk.' },
    { t: 'Down to atoms', s: 'L7', sys: 'mol-0', mult: 1.6, x: `A glutamate receptor, the protein that receives most fast excitatory signals. One structure was measured in rat by X-ray diffraction. The other is a model's prediction for the human protein, dimmer where the model is less sure. Neither has a position in any brain yet: linking molecules to cells is open work.` },
  ].filter((st) => !st.sys || SYS.has(st.sys));
}
function showStep(k) {
  jAt = Math.max(0, Math.min(J.length - 1, k)); const st = J[jAt];
  $('journey').hidden = false; $('j-step').textContent = `Journey · ${jAt + 1} of ${J.length}`; $('j-title').textContent = st.t; $('j-text').textContent = st.x;
  $('j-prev').disabled = jAt === 0; $('j-next').textContent = jAt === J.length - 1 ? 'Explore' : 'Next';
  sfx('step'); snd.hush = performance.now() + 400; journeyTrack(st);
  deselect(); setScale(st.s, false);
  if (st.go) st.go(); else flyToSystem(st.sys, { mult: st.mult, dur: 2400 });
  if (activity && !!st.play !== activity.playing) togglePlay();
}
function endJourney() { $('journey').hidden = true; jAt = -1; if (activity?.playing) togglePlay(); }

// ------------------------------------------------------------------ sound
// Off until the visitor turns it on with the Sound button or the M key. Before that no audio file is
// requested and no audio context exists. The music and sounds are composed; they do not encode data.
const snd = {
  on: false, ctx: null, master: null, fxOut: null, bedOut: null, musOut: null, man: null, buf: new Map(), loops: new Map(),
  vol: 0.6, fx: true, bed: true, follow: true, music: true, track: 0, el: null, last: {}, hush: 0, loading: null,
};
const SND_LEVEL = { fx: 0.8, bed: 0.55, bedUnderMusic: 0.2, music: 0.9, time: 0.6 };
const SCALE_SEMIS = { ALL: -5, L0: 0, L1: 2, L2: 4, L3: 7, L4: 9, L5: 12, L6: 14, L7: 16, T: 19 };
const fmtLen = (sec) => `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, '0')}`;
async function initSound() {
  try { snd.man = await loadJSON('audio', 'data/audio.json'); } catch (e) { snd.man = null; }
  if (!snd.man || !(window.AudioContext || window.webkitAudioContext)) return;       // no audio in this build: no control
  $('sound-group').hidden = false; $('intro-sound').hidden = false;
  const tracks = snd.man.tracks || [];
  if (!tracks.length) { $('mus-box').hidden = true; snd.music = false; if (snd.man.music_note) $('snd-note').textContent += ' ' + snd.man.music_note; }
  $('mus-list').replaceChildren(...tracks.map((t, k) => h('button', { type: 'button', 'data-k': k, onclick: () => playTrack(k) }, h('span', {}, t.title), h('span', { class: 'mono' }, fmtLen(t.seconds)))));
  $('btn-sound').addEventListener('click', () => setSound(!snd.on));
  $('intro-sound').addEventListener('click', () => setSound(!snd.on));
  $('snd-off').addEventListener('click', () => setSound(false));
  $('btn-music').addEventListener('click', () => { const p = $('sound-panel'), open = p.hidden; closeAll(); p.hidden = !open; $('btn-music').setAttribute('aria-expanded', String(open)); if (open) $('evidence').hidden = true; sfx(open ? 'panel-open' : 'panel-close'); });
  $('snd-vol').addEventListener('input', (e) => { snd.vol = e.target.value / 100; if (snd.master) snd.master.gain.setTargetAtTime(snd.vol, snd.ctx.currentTime, 0.05); });
  $('snd-fx').addEventListener('change', (e) => { snd.fx = e.target.checked; if (!snd.fx) stopLoop('time-loop'); else if (activity?.playing) startLoop('time-loop', SND_LEVEL.time, snd.fxOut); });
  $('snd-bed').addEventListener('change', (e) => { snd.bed = e.target.checked; snd.bed ? startLoop('bed-space', 1, snd.bedOut) : stopLoop('bed-space'); });
  $('snd-follow').addEventListener('change', (e) => { snd.follow = e.target.checked; });
  $('mus-play').addEventListener('click', () => (snd.music ? pauseMusic() : playTrack(snd.track)));
  $('mus-prev').addEventListener('click', () => playTrack((snd.track + tracks.length - 1) % tracks.length));
  $('mus-next').addEventListener('click', () => playTrack((snd.track + 1) % tracks.length));
  document.addEventListener('visibilitychange', () => {
    if (!snd.on || !snd.ctx) return;
    if (document.hidden) { snd.ctx.suspend(); snd.el?.pause(); } else { snd.ctx.resume(); if (snd.music && snd.el?.src) snd.el.play().catch(() => {}); }
  });
  renderSound();
}
function renderSound() {
  const b = $('btn-sound'); b.textContent = snd.on ? 'Sound on' : 'Sound off'; b.setAttribute('aria-pressed', String(snd.on));
  b.title = snd.on ? 'Sound is on. Click or press M to turn it off.' : 'Sound is off. Click or press M to turn it on.';
  const i = $('intro-sound'); i.textContent = snd.on ? 'Sound is on. Turn it off' : 'Sound is off. Turn it on'; i.setAttribute('aria-pressed', String(snd.on));
  $('btn-music').hidden = !snd.on; $('sound-sep').hidden = !snd.on;
  if (!snd.on) { $('sound-panel').hidden = true; $('btn-music').setAttribute('aria-expanded', 'false'); }
  const tracks = snd.man?.tracks || [], t = tracks[snd.track];
  for (const el of $('mus-list').children) el.classList.toggle('on', snd.on && snd.music && +el.dataset.k === snd.track);
  $('mus-now').textContent = t ? (snd.music ? 'Playing: ' : 'Paused: ') + t.title : '';
  $('mus-play').textContent = snd.music ? '❚❚' : '▶'; $('mus-play').setAttribute('aria-label', snd.music ? 'Pause music' : 'Play music');
}
async function loadSounds() {
  const names = [...Object.keys(snd.man.sfx || {}), ...Object.keys(snd.man.loops || {})];
  await Promise.all(names.map(async (name) => {
    try {
      const bytes = await loadBytes('sfx-' + name, `audio/sfx/${name}.mp3`);
      snd.buf.set(name, await snd.ctx.decodeAudioData(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)));
    } catch (e) { console.warn('sound not loaded: ' + name); }
  }));
}
async function setSound(on) {
  if (!snd.man || on === snd.on) return;
  snd.on = on; renderSound();
  if (!on) {
    const c = snd.ctx; if (!c) return;
    snd.master.gain.setTargetAtTime(0, c.currentTime, 0.06);
    setTimeout(() => { if (!snd.on) { snd.el?.pause(); for (const name of [...snd.loops.keys()]) stopLoop(name, true); c.suspend(); } }, 350);
    return;
  }
  if (!snd.ctx) {
    const c = (snd.ctx = new (window.AudioContext || window.webkitAudioContext)());
    const g = (to, v) => { const n = c.createGain(); n.gain.value = v; n.connect(to); return n; };
    snd.master = g(c.destination, 0);
    snd.fxOut = g(snd.master, SND_LEVEL.fx); snd.bedOut = g(snd.master, SND_LEVEL.bed); snd.musOut = g(snd.master, 0);
    snd.loading = loadSounds();
  }
  await snd.ctx.resume();
  snd.master.gain.cancelScheduledValues(snd.ctx.currentTime); snd.master.gain.setTargetAtTime(snd.vol, snd.ctx.currentTime, 0.25);
  await snd.loading;
  if (!snd.on) return;
  sfx('on');
  if (snd.bed) startLoop('bed-space', 1, snd.bedOut);
  if (snd.fx && activity?.playing) startLoop('time-loop', SND_LEVEL.time, snd.fxOut);
  if (snd.music && (snd.man.tracks || []).length) playTrack(snd.track);
}
function sfx(name, opts = {}) {
  if (!snd.on || !snd.fx || !snd.ctx) return;
  const b = snd.buf.get(name), now = performance.now(); if (!b) return;
  if (name !== 'step' && name !== 'on' && now < snd.hush) return;
  if (now - (snd.last[name] || 0) < (opts.gap ?? 90)) return;
  snd.last[name] = now;
  const src = snd.ctx.createBufferSource(), g = snd.ctx.createGain();
  src.buffer = b; src.playbackRate.value = opts.rate || 1; g.gain.value = opts.gain ?? 1;
  src.connect(g).connect(snd.fxOut); src.start();
}
function startLoop(name, level, out) {
  if (!snd.on || !snd.ctx || snd.loops.has(name)) return;
  const b = snd.buf.get(name), L = snd.man.loops?.[name]; if (!b || !L) return;
  const src = snd.ctx.createBufferSource(), g = snd.ctx.createGain(), t = snd.ctx.currentTime;
  src.buffer = b; src.loop = true; src.loopStart = L.loop_start_seconds; src.loopEnd = L.loop_start_seconds + L.period_seconds;
  g.gain.value = 0; g.gain.setTargetAtTime(level, t, name === 'bed-space' ? 1.2 : 0.15);
  src.connect(g).connect(out); src.start(t, L.loop_start_seconds);
  snd.loops.set(name, { src, g });
}
function stopLoop(name, now) {
  const L = snd.loops.get(name); if (!L) return; snd.loops.delete(name);
  const t = snd.ctx.currentTime, tc = now ? 0.01 : name === 'bed-space' ? 0.6 : 0.12;
  L.g.gain.cancelScheduledValues(t); L.g.gain.setTargetAtTime(0, t, tc); L.src.stop(t + tc * 6 + 0.05);
}
function duckBed() { if (snd.ctx) snd.bedOut.gain.setTargetAtTime(snd.music && snd.el && !snd.el.paused ? SND_LEVEL.bedUnderMusic : SND_LEVEL.bed, snd.ctx.currentTime, 1.5); }
function playTrack(k) {
  const tracks = snd.man?.tracks || []; if (!snd.on || !snd.ctx || !tracks.length) return;
  if (!snd.el) {
    snd.el = new Audio(); snd.el.preload = 'none';
    snd.ctx.createMediaElementSource(snd.el).connect(snd.musOut);
    snd.el.addEventListener('ended', () => playTrack((snd.track + 1) % tracks.length));
    snd.el.addEventListener('error', () => { snd.music = false; renderSound(); duckBed(); });
  }
  const same = k === snd.track && snd.el.src && !snd.el.ended, t = snd.ctx.currentTime;
  snd.track = k; snd.music = true; renderSound();
  const begin = () => {
    if (!snd.on || !snd.music || snd.track !== k) return;
    if (!same) snd.el.src = `audio/tracks/${tracks[k].file}`;
    snd.el.play().then(() => { snd.musOut.gain.cancelScheduledValues(snd.ctx.currentTime); snd.musOut.gain.setTargetAtTime(SND_LEVEL.music, snd.ctx.currentTime, 0.5); duckBed(); })
      .catch(() => { snd.music = false; renderSound(); duckBed(); });
  };
  if (same || snd.el.paused) begin(); else { snd.musOut.gain.setTargetAtTime(0, t, 0.25); setTimeout(begin, 900); }
}
function pauseMusic() {
  snd.music = false; renderSound(); if (!snd.el || !snd.ctx) return;
  snd.musOut.gain.setTargetAtTime(0, snd.ctx.currentTime, 0.2);
  setTimeout(() => { if (!snd.music) { snd.el.pause(); duckBed(); } }, 700);
}
function journeyTrack(st) {
  const tracks = snd.man?.tracks || []; if (!snd.on || !snd.music || !snd.follow || tracks.length < 4) return;
  const k = st.sys === 'zapbench' ? 2 : st.sys?.startsWith('mol-') ? 3 : st.sys === 'h01' || st.sys === 'mouse' ? 1 : 0;
  if (k !== snd.track) playTrack(k);
}

// ------------------------------------------------------------------ chrome
const SHEETS = ['search', 'gapmap', 'structure', 'implog', 'layers-panel', 'sound-panel'];
const anyOpen = () => SHEETS.some((id) => !$(id).hidden);
function closeAll() { for (const id of SHEETS) $(id).hidden = true; $('btn-layers').setAttribute('aria-expanded', 'false'); $('btn-music').setAttribute('aria-expanded', 'false'); }
$('btn-search').addEventListener('click', openSearch);
$('btn-layers').addEventListener('click', () => { const p = $('layers-panel'); const open = p.hidden; closeAll(); p.hidden = !open; $('btn-layers').setAttribute('aria-expanded', String(open)); if (open) $('evidence').hidden = true; sfx(open ? 'panel-open' : 'panel-close'); });
$('btn-gaps').addEventListener('click', () => { closeAll(); $('gapmap').hidden = false; sfx('panel-open'); });
$('gap-close').addEventListener('click', () => { $('gapmap').hidden = true; sfx('panel-close'); });
$('btn-structure').addEventListener('click', () => { closeAll(); $('structure').hidden = false; sfx('panel-open'); });
$('depth-cues').addEventListener('change', (e) => { depthCues = e.target.checked; writeHash(); });
$('btn-log').addEventListener('click', () => { closeAll(); $('implog').hidden = false; sfx('panel-open'); });
$('lg-close').addEventListener('click', () => { $('implog').hidden = true; sfx('panel-close'); });
$('implog').addEventListener('click', (e) => { if (e.target === $('implog')) $('implog').hidden = true; });
$('st-close').addEventListener('click', () => { $('structure').hidden = true; sfx('panel-close'); });
$('structure').addEventListener('click', (e) => { if (e.target === $('structure')) $('structure').hidden = true; });
$('gapmap').addEventListener('click', (e) => { if (e.target === $('gapmap')) $('gapmap').hidden = true; });
$('ev-close').addEventListener('click', deselect);
$('mode-flag').addEventListener('click', () => setMode('flag'));
$('mode-source').addEventListener('click', () => setMode('source'));
$('btn-journey').addEventListener('click', () => { closeAll(); showStep(0); });
$('j-prev').addEventListener('click', () => showStep(jAt - 1));
$('j-next').addEventListener('click', () => (jAt === J.length - 1 ? endJourney() : showStep(jAt + 1)));
$('j-end').addEventListener('click', endJourney);
function leaveIntro(journey) { document.body.classList.remove('pre'); $('intro').classList.add('out'); setTimeout(() => { $('intro').hidden = true; }, 700); if (journey) showStep(0); else overview(); }
$('intro-start').addEventListener('click', () => leaveIntro(true));
$('intro-skip').addEventListener('click', () => leaveIntro(false));

let booted = false;
function writeHash() {
  if (!booted) return;
  const p = new URLSearchParams({ k: scale, t: cam.t.map((v) => v.toFixed(2)).join(','), d: cam.d.toFixed(2), y: cam.yaw.toFixed(3), p: cam.pitch.toFixed(3) });
  if (!depthCues) p.set('dc', '0');
  history.replaceState(null, '', '#' + p.toString());
}
function readHash() {
  if (location.hash.length < 4) return false;
  const p = new URLSearchParams(location.hash.slice(1)), t = (p.get('t') || '').split(',').map(Number), d = +p.get('d');
  if (t.length !== 3 || t.some(isNaN) || !(d > 0)) return false;
  cam.t = t; cam.d = d; cam.yaw = +p.get('y') || 0; cam.pitch = +p.get('p') || 0;
  depthCues = p.get('dc') !== '0'; const dcb = $('depth-cues'); if (dcb) dcb.checked = depthCues;
  const k = p.get('k'); if (STOPS.some((s) => s.id === k)) setScale(k, false);
  return true;
}

// ------------------------------------------------------------------ boot
async function boot() {
  resize();
  try { A = await loadJSON('atlas', 'data/atlas.json'); } catch (e) { A = null; }
  if (!A) fatal('viewer/data/atlas.json is missing. Build it with: /usr/bin/python3 -I pipelines/build_viewer_data.py');
  if (EMB('sources')) document.querySelector('.navlink')?.addEventListener('click', async (ev) => {
    ev.preventDefault();
    window.open(URL.createObjectURL(new Blob([await loadBytes('sources', '')], { type: 'text/html' })), '_blank', 'noopener');
  });
  for (const s of A.systems) SYS.set(s.id, s);
  for (const L of A.layers) setupLayer(L);
  for (const Ln of A.lines) setupLines(Ln);
  setupBoxes(); buildLabels(); buildRail(); buildSystems(); buildLayersPanel(); buildGapMap(); buildIndex(); buildStructure(); buildLog(); buildJourney();
  $('counts').textContent = `${fmtN(A.counts.stars)} stars · ${fmtN(A.counts.records_total)} records`;
  $('intro-facts').textContent = `${fmtN(A.counts.stars)} stars from ${fmtN(A.counts.records_total)} validated records. ${fmtN(A.counts.by_flag.MEASURED || 0)} measured, ${fmtN(A.counts.by_flag.PREDICTED || 0)} predicted, ${fmtN(A.counts.by_flag.MODELED || 0)} modeled, ${A.counts.by_flag.GAP || 0} marked as gaps.`;
  setScale('ALL', false);
  cam.t = [0, 0, -8]; cam.d = 260; cam.yaw = 0.2; cam.pitch = 0.2;
  const fromLink = readHash(); booted = true;
  if (fromLink) { $('intro').hidden = true; document.body.classList.remove('pre'); } else flyTo([0, 0, -8], 150, { yaw: 0.55, pitch: 0.3, dur: 5000 });
  await loadActivity();
  await initSound();
  window.__atlas = { A, LAYERS, LINES, cam, setScale, flyToSystem, select, pick, project, pointOf, snd };
  requestAnimationFrame(frame);
}
boot();
