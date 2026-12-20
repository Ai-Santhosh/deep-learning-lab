// A tray of pearls that shows one whole matrix. The GPU draws every pearl, so tens of thousands of numbers stay smooth.
// Coral is above zero, blue is below, and a bigger pearl is a bigger number.
import { THREE, slab, porcelain, goldFrame, FONT } from './world.js';
const NONE = 1e9, WARM = '#f6ecd9', COOL = '#eef1f8';
function pearls(u) {
  const m = new THREE.MeshPhysicalMaterial({ color: '#fff', roughness: 0.28, clearcoat: 1, clearcoatRoughness: 0.1, envMapIntensity: 0.75 });
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vG; varying vec3 vAx; varying vec3 vAy;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvG = uv; vAx = normalize(normalMatrix * vec3(1., 0., 0.)); vAy = normalize(normalMatrix * vec3(0., 1., 0.));');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec2 vG; varying vec3 vAx; varying vec3 vAy; uniform sampler2D uT; uniform vec2 uN, uC; uniform float uRev, uDim; uniform vec4 uHi; uniform vec3 uBase; vec2 gP; float gIn, gR;`)
      .replace('#include <color_fragment>', `{
        vec2 g = vec2(vG.x, 1. - vG.y) * uN, id = min(floor(g), uN - 1.), sc = uC / min(uC.x, uC.y), w = fwidth(g) * sc; float aa = max(max(w.x, w.y), .001), far = smoothstep(.3, .9, aa);
        gP = (g - id - .5) * sc; float raw = texelFetch(uT, ivec2(id), 0).r; bool none = raw > 1e8; float on = step((id.y + (id.x + .5) / uN.x) / uN.y, uRev), v = none ? 0. : clamp(raw, -1.2, 1.2) * on, a = min(abs(v), 1.);
        gR = none || on < .5 ? .09 : mix(.2, .47, pow(a, .55)); float r = length(gP); gIn = (1. - smoothstep(gR - aa * .7, gR + aa * .7, r)) * (1. - far);
        vec3 tone = v > 0. ? vec3(.9, .1, .045) : vec3(.03, .155, .72), pearl = none || on < .5 ? uBase * .72 : mix(vec3(.93), tone, pow(a, .75)), base = uBase;
        bool row = uHi.z > .5 && abs(id.y - uHi.x) < .5, col = uHi.w > .5 && abs(id.x - uHi.y) < .5; float lit = uHi.z + uHi.w < .5 ? 1. : (row || col) ? 1. : 0.; if (lit > .5 && uHi.z + uHi.w > .5) base = vec3(1., .78, .42); pearl = mix(base, pearl, lit > .5 ? 1. : .28);
        base *= 1. - .2 * (1. - smoothstep(gR, gR + .18, r)) * (1. - far); float cover = min(.85, 3.14 * gR * gR / (sc.x * sc.y));
        diffuseColor.rgb = mix(mix(base, pearl, mix(gIn, cover * 1.25, far)), vec3(.80, .85, .92), uDim);
      }`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        { vec2 q = gP / gR; float h = sqrt(max(.06, 1. - dot(q, q))); normal = normalize(mix(normal, normalize(vAx * q.x - vAy * q.y + normal * (h + .25)), gIn * (1. - uDim))); }`);
  };
  m.customProgramCacheKey = () => 'pearls'; return m;
}
export class Plate {
  constructor(world, { id, name, rows, cols, cw, ch, at: [x, y], weight = false }) {
    Object.assign(this, { id, name, rows, cols, cw, ch, x, y, weight, w: cols * cw, h: rows * ch, dim: 0, rev: 1 }); this.data = new Float32Array(rows * cols).fill(NONE); this.tex = new THREE.DataTexture(this.data, cols, rows, THREE.RedFormat, THREE.FloatType); this.tex.needsUpdate = true;
    this.u = { uT: { value: this.tex }, uN: { value: new THREE.Vector2(cols, rows) }, uC: { value: new THREE.Vector2(cw, ch) }, uRev: { value: 1 }, uDim: { value: 0 }, uHi: { value: new THREE.Vector4() }, uBase: { value: new THREE.Color(weight ? WARM : COOL) } };
    const g = (this.mesh = new THREE.Group()), back = (this.back = slab(this.w + 0.12, this.h + 0.12, 0.16, porcelain(weight ? WARM : '#f3f5fa'), 0.05)); this.face = new THREE.Mesh(new THREE.PlaneGeometry(this.w, this.h), pearls(this.u)); this.face.position.z = 0.084; this.face.receiveShadow = true; g.add(back, this.face); if (weight) { const f = goldFrame(this.w + 0.12, this.h + 0.12, 0.022); f.position.z = 0.07; g.add(f); } g.position.set(x, y, 0); world.root.add(g);
  }
  // values row by row; rows past the end stay empty. mask(i, j) hides a cell.
  fill(d, r = this.rows, max, mask) { const { rows, cols, data } = this; this.raw = d; this.used = r; if (!max) { let s = 0; const n = r * cols; for (let i = 0; i < n; i++) s += d[i] * d[i]; max = Math.max(0.02, Math.sqrt(s / n) * 2.2); } for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) data[i * cols + j] = i >= r || mask?.(i, j) ? NONE : d[i * cols + j] / max; this.tex.needsUpdate = true; }
  val(i, j) { return this.raw[i * this.cols + j]; }
  shows(i, j) { return i < this.used && this.data[i * this.cols + j] < 1e8 && (i + (j + 0.5) / this.cols) / this.rows <= this.rev; }
  reveal(v) { this.rev = this.u.uRev.value = v; }
  // A place on the plate: one pearl, the middle of a row, or the middle of a column.
  spot(i, j) { return new THREE.Vector3(this.x + (j === undefined ? 0 : (j + 0.5 - this.cols / 2) * this.cw), this.y + (i === undefined ? 0 : (this.rows / 2 - i - 0.5) * this.ch), 0.14); }
  cell(uv) { return [Math.min(this.rows - 1, Math.floor((1 - uv.y) * this.rows)), Math.min(this.cols - 1, Math.floor(uv.x * this.cols))]; }
  light(i, j) { this.u.uHi.value.set(i ?? 0, j ?? 0, i === undefined ? 0 : 1, j === undefined ? 0 : 1); }
  fade(k, dt) { const d = this.u.uDim; d.value += (k - d.value) * Math.min(1, dt * 12); this.back.material.color.set(this.weight ? WARM : '#f3f5fa').lerp((this.c2 ??= new THREE.Color('#d6dde9')), d.value); }
}
// Words printed next to the rows of a plate, or standing above its columns.
export class Words {
  constructor(world, n, step, [x, y], up = false) { this.n = n; this.up = up; const W = up ? n * step : 1.02, H = up ? 1 : n * step, k = 190, c = (this.c = document.createElement('canvas')); c.width = W * k; c.height = H * k; this.k = k; this.step = step; this.tex = new THREE.CanvasTexture(c); this.tex.colorSpace = THREE.SRGBColorSpace; this.tex.anisotropy = 8; const m = (this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({ map: this.tex, transparent: true, toneMapped: false, depthWrite: false }))); m.position.set(x, y, 0.1); Object.assign(this, { x, y, w: W, h: H }); world.root.add(m); document.fonts?.load('600 20px "Instrument Sans Variable"').then(() => this.draw()); }
  write(list) { this.list = list; this.draw(); }
  light(i) { if (i !== this.hi) { this.hi = i; this.draw(); } }
  draw() { if (!this.list) return; const { c, k, step, up } = this, g = c.getContext('2d'), s = step * k; g.clearRect(0, 0, c.width, c.height); g.textBaseline = 'middle'; this.list.forEach((t, i) => { const on = this.hi === undefined || this.hi === i; g.font = `${this.hi === i ? 700 : 560} ${s * 0.92}px ${FONT}`; g.fillStyle = on ? '#1b2436' : '#1b243680'; g.save(); if (up) { g.translate((i + 0.5) * s, c.height - 6); g.rotate(-Math.PI / 2); g.textAlign = 'left'; } else { g.translate(c.width - 10, (i + 0.5) * s); g.textAlign = 'right'; } g.fillText(t, 0, 0); g.restore(); }); this.tex.needsUpdate = true; }
}
